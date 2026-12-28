"""Run with isolated loopback and fake credentials only."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from deploy import ha_proxy
from server.ha_readonly import ReadonlyHA


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope='module')
def stack(tmp_path_factory):
    folder = tmp_path_factory.mktemp('private')
    key = 'deaf' * 16
    (folder / 'client.key').write_text(key)
    calls = []
    replies = {}

    class HA(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers.get('Authorization')))
            status, data = replies[self.path]
            self.send_response(status)
            self.send_header('Location', '/api/states/light.other')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

    with serve(HA) as port, serve(ha_proxy.handler(folder, port)) as proxy:
        with httpx.Client(base_url=f'http://127.0.0.1:{proxy}', trust_env=False,
                          headers={'Authorization': 'Bearer ' + key}) as client:
            yield folder, calls, replies, client, key


@pytest.fixture
def setup(stack):
    folder, calls, replies, client, key = stack
    for name, value in {'allow.json': '{"light.desk":"light","sensor.air":"humidity"}',
                        'ha.token': 'fake-upstream-only'}.items():
        (folder / name).write_text(value)
    for p in folder.iterdir():
        p.chmod(0o600)
    calls.clear()
    replies.clear()
    return stack


def test_auth_empty_and_invalid_policy(setup):
    folder, calls, _, client, _ = setup
    path = '/api/states/light.desk'
    assert client.get('/healthz', headers={'Authorization':'Bearer bad'}).status_code == 401
    assert client.get(path, headers={'Authorization':''}).status_code == 401
    for raw in ('{}', '[]', 'bad', '{"light.desk":"light","lock.door":"lock"}',
                '{"light.desk":"light","light.desk":"light"}', '{"light.desk":"fan"}'):
        (folder / 'allow.json').write_text(raw)
        assert client.get(path).status_code == 403
    assert not calls


@pytest.mark.parametrize('path', ['/api/states','/api/services','/api/states/light.other',
                                  '/api/states/light.desk?x', '/api/states/light%2edesk',
                                  '/api/states/light.desk/', '/api/states/lock.gate'])
def test_no_forwarding_unlisted(setup, path):
    _, calls, _, client, _ = setup
    assert client.get(path).status_code in (403,404)
    assert not calls


def test_no_control_and_key_permissions(setup):
    folder, calls, _, client, _ = setup
    path = '/api/states/light.desk'
    for verb in ('POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'):
        assert client.request(verb, path).status_code == 405
    for name in ('client.key','allow.json','ha.token'):
        f = folder / name
        f.chmod(0o644)
        assert client.get(path).status_code in (401,403,503)
        f.chmod(0o600)
    assert not calls


def test_ha_failure_and_response_minimisation(setup):
    _, calls, replies, client, _ = setup
    path = '/api/states/sensor.air'
    attrs = {'friendly_name':'private','device_class':'humidity','unit_of_measurement':'%'}
    data = {'entity_id':'sensor.air','state':'45','attributes':attrs, 'context':'private'}
    for status, bad in [(302,data), (401,data), (200,dict(data, entity_id='sensor.other')),
                        (200,dict(data,state='private')), (200,dict(data,state='150'))]:
        replies[path] = status, bad
        response = client.get(path)
        assert response.status_code == 502 and 'private' not in response.text
    replies[path] = 200, data
    response = client.get(path)
    assert response.status_code == 200 and 'private' not in response.text
    assert response.json()['attributes']['unit_of_measurement'] == '%'
    assert calls == [(path,'Bearer fake-upstream-only')] * 6


def test_real_reader_and_immediate_revocation(setup):
    import asyncio
    folder, calls, replies, client, key = setup
    path = '/api/states/light.desk'
    replies[path] = 200, {'entity_id':'light.desk', 'state':'on','attributes':{'name':'private'}}
    reader = ReadonlyHA(str(client.base_url), key, [{'entity_id':'light.desk','name':'台灯','room':'study'}])
    async def read():
        async with httpx.AsyncClient(base_url=client.base_url, trust_env=False,
                                     headers={'Authorization': 'Bearer ' + key}) as conn:
            return await reader._get(conn, reader.entities[0])
    assert asyncio.run(read()) == '开启'
    (folder / 'allow.json').write_text('{}')
    assert client.get(path).status_code == 403
    assert len(calls) == 1


def test_revoke_while_reading(setup, monkeypatch):
    folder, calls, _, client, _ = setup

    def withdraw(port, token, eid, kind):
        (folder / 'allow.json').write_text('{}')
        return {'entity_id': eid, 'state': 'on'}

    monkeypatch.setattr(ha_proxy, 'read_one', withdraw)
    assert client.get('/api/states/light.desk').status_code == 403
    assert client.get('/healthz').json() == {'ok': True, 'allowed': 0}
    assert not calls
