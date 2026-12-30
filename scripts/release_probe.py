"""Internal child of verify_release_recovery. Never run against a host household."""
import asyncio
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import threading
import time


def launch_ha():
    calls = []

    class Fixture(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            if self.path != '/api/states/light.study' or self.headers.get('Authorization') != 'Bearer fixture':
                self.send_error(403)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"entity_id":"light.study","state":"on","attributes":{}}')

    server = ThreadingHTTPServer(('127.0.0.1', 0), Fixture)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = Path('/tmp/ha.json')
    config.write_text(json.dumps(dict(url=f'http://127.0.0.1:{server.server_port}', token='fixture',
                                      entities=[dict(entity_id='light.study', room='study', name='主灯')])))
    config.chmod(0o600)
    os.environ['XIAOSHU_HA_READ_CONFIG'] = str(config)
    return server, calls


def configure(phase):
    sys.path[:0] = ['/app', '/packages']
    import tests.conftest  # before app import; override only inside disposable mounts below
    migrated = phase in ('upgrade', 'degraded', 'rollback')
    os.environ.update(XIAOSHU_HOUSEHOLD_DB='/state/household.db', XIAOSHU_SKIP_WARMUP='1',
                      XIAOSHU_RUNTIME_DIR='/tmp/runtime', XIAOSHU_AB_CLI_BIN='/bin-agent',
                      XIAOSHU_AB_DB='/state/migrated.db' if migrated else '/state/family.db',
                      XIAOSHU_NODE_REGISTRY='/run/profiles/nodes.json',
                      XIAOSHU_MEDIA_REGISTRY='/run/profiles/media.json', XIAOSHU_ONKYO_HOST='',
                      FREEHAND_HOME='/run/freehand', XIAOSHU_FREEHAND_PROJECTS='/demo', OPENBLAS_NUM_THREADS='1')
    if phase in ('upgrade', 'degraded', 'invalid'):
        assert not Path('/run/legacy.db').exists() and not Path('/run/profiles/presence.db').exists()
        assert {p.name for p in Path('/run/presence').iterdir()} == {'presence.json'}
        os.environ.update(XIAOSHU_PRESENCE_VIEW='/run/presence', XIAOSHU_WINDOWS_BINDING='1' * 32, XIAOSHU_WINDOWS_PRIVATE_ROOT='/hidden',
                          XIAOSHU_WINDOWS_NODE='/run/windows/windows-node.json',
                          XIAOSHU_ROUTER_RECEIPT='/run/router/router-status.json')
    else:
        os.environ['XIAOSHU_PRESENCE_DB'] = '/run/legacy.db'
    if phase == 'upgrade':
        from scripts.migrate_family_memory import migrate, rows
        old, new = Path('/state/family.db'), Path('/state/migrated.db')
        assert migrate(old, new, Path('/bin-agent')) == 2 and rows(old) == rows(new)
        try:
            migrate(old, new, Path('/bin-agent'))
        except ValueError:
            pass
        else:
            raise AssertionError('overwrote existing partition')


async def check_state(runtime, phase):
    store, ab = runtime.store, runtime.ab
    if phase == 'seed':
        store.set_setting('privacy_lock:child', '1')
        store.set_setting('router_reboot_until', '123')
        assert (await ab.save_family_memory(scope='family:parent', content='parent only', key='restricted'))[0]
    if phase in ('seed', 'upgrade'):
        store.record_turn(member_id='dad', session_id='demo', device_name='test', user_text=phase,
                          assistant_text='answer', route='test')
        assert (await ab.save_family_memory(scope='family:shared', content=phase, key=phase))[0]
    expected = ['seed'] if phase in ('seed', 'restore') else ['upgrade', 'seed']
    assert [turn['user_text'] for turn in store.list_turns(member_id='dad')] == expected
    assert store.get_setting('privacy_lock:child', '0') == '1'
    assert store.get_setting('router_reboot_until', '0') == '123'
    shared = await ab.list_family_memories(allowed_scopes=['family:shared'])
    assert sorted(item.content for item in shared) == sorted(expected)
    parents = await ab.list_family_memories(allowed_scopes=['family:parent'])
    assert [item.content for item in parents] == ['parent only']


async def websocket(port, context):
    import websockets
    async with websockets.connect(f'wss://127.0.0.1:{port}/ws/companion', ssl=context, open_timeout=5) as ws:
        assert json.loads(await asyncio.wait_for(ws.recv(), 4))['type'] == 'ready'
        await ws.send(json.dumps({'type': 'ping'}))
        assert json.loads(await asyncio.wait_for(ws.recv(), 4))['type'] == 'pong'


def check_web(api, phase, calls):
    import uvicorn
    key, cert = '/tmp/key.pem', '/tmp/cert.pem'
    subprocess.run(['/usr/bin/openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
                    '-config', '/dev/null', '-subj', '/CN=localhost', '-addext', 'subjectAltName=IP:127.0.0.1', '-keyout', key,
                    '-out', cert], check=True, stderr=subprocess.PIPE, timeout=8)
    context = ssl.create_default_context(cafile=cert)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api.app, lifespan='on', access_log=False, log_level='error',
                                           ssl_keyfile=key, ssl_certfile=cert))
    worker = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    worker.start()

    def get(route, code=200, grant=None):
        conn = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
        try:
            conn.request('GET', route, headers={'X-Advanced-Token': grant} if grant else {})
            res = conn.getresponse()
            raw = res.read()
            assert res.status == code, (route, res.status)
            if route == '/':
                return raw
            if route == directory and code == 200:
                assert res.getheader('Cache-Control') == 'no-store'
                assert not any(item in raw for item in (b'SHA256:', b'/run/', b'light.study', b'sample-ab'))
            return json.loads(raw)
        finally:
            conn.close()

    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        assert server.started
        assert b'routerReboot' in get('/')
        asyncio.run(websocket(port, context))
        directory = '/api/parent/device-directory'
        get(directory, 403)
        assert not calls
        grant = api.RUNTIME.issue_advanced_token('dad')[0]
        sessions = get('/api/parent/freehand/sessions', grant=grant)
        assert not sessions['can_send'] and len(sessions['sessions']) == int(phase != 'degraded')
        entries = get(directory, grant=grant)['entries']
        assert any(r['name'] == 'Apple TV 3' for r in entries)
        windows, = [r for r in entries if r['key'] == 'node:windows']
        metrics = ' '.join(windows['capabilities'])
        if phase == 'upgrade':
            assert 'CPU 24%' in metrics and '心跳有效' in metrics
            assert get('/api/home/devices')['adapters']['internet_router']['uptime_s'] == 123
        if phase == 'degraded':
            assert windows['status'] == '系统状态未知' and '节点配对已撤销' in metrics
            assert 'CPU' not in metrics and '心跳源不可用' in metrics
            assert get('/api/home/devices')['adapters']['internet_router']['reachable'] is None
            assert not any(r['source'] == 'HA REST · 只读' for r in entries)
        else:
            assert calls == ['/api/states/light.study']
            assert any(r['source'] == 'HA REST · 只读' and '开' in r['status'] for r in entries)
        api.RUNTIME.store.set_setting('privacy_lock:dad', '1')
        get(directory, 403, grant)
        get('/api/parent/freehand/sessions', 403, grant)
        api.RUNTIME.store.set_setting('privacy_lock:dad', '0')
        api.RUNTIME.revoke_advanced_token(grant)
        get(directory, 403, grant)
    finally:
        server.should_exit = True
        worker.join(6)
        assert not worker.is_alive()


def main(phase):
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    assert all(not Path(p).exists() for p in ('/home', '/run/user', '/hidden', '/4TNVMe3', '/Media'))
    assert not {'SSH_AUTH_SOCK', 'DBUS_SESSION_BUS_ADDRESS', 'XIAOSHU_ROUTER_SSH'} & os.environ.keys()
    assert os.statvfs('/app/server').f_flag & os.ST_RDONLY
    assert os.statvfs('/run/profiles').f_flag & os.ST_RDONLY
    os.umask(0o077)
    configure(phase)
    if phase == 'invalid':
        try:
            from server import app
        except RuntimeError as exc:
            assert str(exc) == 'windows_boundary_not_isolated'
            print('invalid: writable receipt rejected before runtime initialization')
            return
        raise AssertionError('unsafe startup succeeded')
    ha, calls = launch_ha() if phase != 'degraded' else (None, [])
    try:
        from server import app
        asyncio.run(check_state(app.RUNTIME, phase))
        check_web(app, phase, calls)
        print(f'{phase}: household + scoped AB, HTTPS/WSS, directory, dependencies and relock passed')
    finally:
        if ha:
            ha.shutdown()
            ha.server_close()


if __name__ == '__main__':
    if not __debug__ or not sys.flags.isolated or Path(__file__) != Path('/probe.py'):
        raise SystemExit('use scripts.verify_release_recovery')
    main(sys.argv[1])
