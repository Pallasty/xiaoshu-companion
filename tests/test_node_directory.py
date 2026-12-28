"""Synthetic parent-only registry; no external node or real home credentials."""
import json
from unittest.mock import AsyncMock

import pytest

from server import app as api
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401

PATH = '/api/parent/device-directory'
NODES = PATH + '?scope=nodes'
PROFILES = {'local': [], 'windows': ['10.1.2.3', '192.168.2.3', '10.1.2.3'],
            'automation': ['192.168.2.99'], 'laptop': [], 'iphone6s': []}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / 'nodes.json'
    path.write_text(json.dumps({k: {'addresses': v} for k, v in PROFILES.items()}))
    path.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_NODE_REGISTRY', str(path))
    return path


def test_nodes_only_and_full(env, registry, monkeypatch):
    nodes = api.node_directory
    monkeypatch.setattr(nodes, '_proxy_status', AsyncMock(return_value='代理可达，授权映射 0 项'))
    monkeypatch.setattr(nodes, '_resources', lambda: ['内存可用 4 GiB'])
    monkeypatch.setattr(env.rt.router, 'check_fast_llm_health', AsyncMock(side_effect=TimeoutError('SECRET')))
    headers = admin(env)[1]
    response = env.client.get(NODES, headers=headers)
    assert response.headers['cache-control'] == 'no-store'
    data = response.json()
    assert data['scope'] == 'nodes' and len(data['entries']) == 5
    rows = {r['key']: r for r in data['entries']}
    assert rows['node:windows']['addresses'] == ['10.1.2.3', '192.168.2.3']
    assert '未知' in rows['node:windows']['status']
    assert rows['node:local']['checked_at'] and '内存可用' in response.text and '模型未确认' in response.text
    assert '代理可达' in response.text and '主机状态未知' in rows['node:automation']['status']
    for k in ['windows', 'laptop', 'iphone6s']:
        assert rows['node:' + k]['checked_at'] is None
    assert response.text.count('待配对') == 2 and 'SECRET' not in response.text
    env.inventory.assert_not_awaited()
    env.control.assert_not_awaited()
    assert env.client.get(PATH + '?scope=bad', headers=headers).status_code == 400
    env.inventory.assert_not_awaited()
    full = env.client.get(PATH, headers=headers).json()['entries']
    assert len([r for r in full if r['key'].startswith('node:')]) == 5
    env.inventory.assert_awaited_once()
    assert '10.1.2.3' not in env.client.get('/api/home/devices').text


def test_nodes_recheck_grant(env, registry, monkeypatch):
    probe = AsyncMock()
    monkeypatch.setattr(api.node_directory, '_proxy_status', probe)
    assert env.client.get(NODES).status_code == 403
    probe.assert_not_awaited()
    token, headers = admin(env)

    async def expire():
        env.rt.revoke_advanced_token(token)
        return '代理可达'

    probe.side_effect = expire
    response = env.client.get(NODES, headers=headers)
    assert response.status_code == 403 and '10.1.2.3' not in response.text


@pytest.mark.parametrize('bad', ['permissions', 'symlink', 'invalid', 'shared', 'url', 'public', 'unknown'])
def test_invalid_profile_fails_closed(env, registry, bad, monkeypatch):
    if bad == 'permissions':
        registry.chmod(0o644)
    elif bad == 'symlink':
        registry.symlink_to(registry.rename(registry.with_suffix('.old')))
    elif bad == 'invalid':
        registry.write_text('{')
    else:
        value = {'shared': {'laptop': ['10.1.2.3']}, 'url': {'windows': ['http://private']},
                 'public': {'windows': ['8.8.8.8']}, 'unknown': {'new': []}}[bad]
        registry.write_text(json.dumps({k: {'addresses': v} for k, v in (PROFILES | value).items()}))
    probe = AsyncMock()
    monkeypatch.setattr(api.node_directory, '_proxy_status', probe)
    response = env.client.get(NODES, headers=admin(env)[1])
    assert response.json()['entries'] == [] and '不可用' in response.text
    assert '10.1.2.3' not in response.text
    probe.assert_not_awaited()
    env.inventory.assert_not_awaited()


def test_proxy_health_contract(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from server import node_directory as nodes
    folder = tmp_path / '.xiaoshu-ha'
    folder.mkdir()
    key = folder / 'client.key'
    key.write_text('a' * 64)
    key.chmod(0o600)
    monkeypatch.setenv('HOME', str(tmp_path))
    replies = [(200, {'ok': True, 'allowed': 0}), (401, {}), (302, {}),
               (200, {'ok': True, 'allowed': True}), (200, {'ok': True, 'allowed': 25})]
    seen = []

    def handler(req):
        seen.append((req.method, str(req.url), req.headers.get('authorization') == 'Bearer ' + 'a' * 64))
        status, data = replies.pop(0)
        return httpx.Response(status, headers={'Location': 'https://example.invalid'},
                              stream=httpx.ByteStream(json.dumps(data).encode()))

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    assert '映射 0 项' in asyncio.run(nodes._proxy_status())
    assert '鉴权未通过' in asyncio.run(nodes._proxy_status())
    for _ in range(3):
        assert asyncio.run(nodes._bounded(nodes._proxy_status())) is None
    assert seen == [('GET', 'http://127.0.0.1:18123/healthz', True)] * 5


def test_registry_rejects_duplicate_keys_and_unsafe_labels(registry):
    for raw in ['{"local":{},"local":{}}', '{"local":{"host":"a/b"}}',
                '{"windows":{"token":"secret"}}', '{"windows":{"addresses":[123]}}']:
        registry.write_text(raw)
        with pytest.raises(ValueError):
            api.node_directory._registry(registry)


def test_partial_resource_sample(monkeypatch):
    nodes = api.node_directory
    ticks = iter([(20, 5), (40, 10)])
    monkeypatch.setattr(nodes, '_cpu_ticks', lambda: next(ticks))
    monkeypatch.setattr(nodes, '_memory', lambda: '内存可用 4 GiB')

    def unavailable():
        raise OSError('private')

    monkeypatch.setattr(nodes, '_disk', unavailable)
    result = nodes._resources()
    assert result[:2] == ['CPU 75%', '内存可用 4 GiB']
    assert 'private' not in str(result)


def test_no_registry_no_probes(env, monkeypatch):
    monkeypatch.delenv('XIAOSHU_NODE_REGISTRY', raising=False)
    data = env.client.get(NODES, headers=admin(env)[1]).json()
    assert data['entries'] == [] and data['node_registry'] == '未配置'
    env.rt.router.check_fast_llm_health.assert_not_awaited()
    env.inventory.assert_not_awaited()
