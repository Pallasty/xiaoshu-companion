"""Synthetic W3 fixtures; neither SSH nor the production registry is used."""
import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from server import app as api, node_directory as nodes
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401


@pytest.fixture
def paired(tmp_path, monkeypatch):
    registry = tmp_path / 'nodes.json'
    registry.write_text(json.dumps({'windows': {'host': 'DEMO-WIN', 'addresses': ['10.1.2.3', '192.168.2.3']}}))
    registry.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_NODE_REGISTRY', str(registry))
    path = tmp_path / 'windows-node.json'
    data = dict(schema='ab.windows.binding.v1', host='demo-win', binding='1' * 32,
                pin='SHA256:' + 'x' * 43, state='fresh', received_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                resources_v1={'cpu_pct': 24, 'memory_mib': [512, 2048]})
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_WINDOWS_NODE', str(path))
    monkeypatch.setenv('XIAOSHU_WINDOWS_BINDING', data['binding'])
    monkeypatch.setattr(api, '_can_access_freehand', lambda _: True)
    return path, data


@pytest.mark.parametrize('scope', ['nodes', 'all'])
def test_w3_independent_of_session_and_redacted(env, paired, monkeypatch, scope):
    path, data = paired
    no_session = Mock(side_effect=AssertionError('no session binding'))
    monkeypatch.setattr(nodes, '_presence', no_session)
    url = '/api/parent/device-directory?scope=' + scope
    headers = admin(env)[1]
    res = env.client.get(url, headers=headers)
    row, = [r for r in res.json()['entries'] if r['key'] == 'node:windows']
    assert '节点已响应' in row['status'] and '在线' not in row['status']
    assert 'CPU 24%' in row['capabilities'] and 'AB 会话未绑定' in row['capabilities']
    assert len(row['addresses']) == 2 and row['access'] == 'L0 只读'
    assert all(s not in res.text for s in [data['pin'], data['binding'], data['boot_id'], str(path)])
    no_session.assert_not_called()
    path.write_text(json.dumps(dict(schema=data['schema'], state='revoked')))
    revoked = env.client.get(url, headers=headers)
    assert '已撤销' in revoked.text and 'CPU 24%' not in revoked.text


@pytest.mark.parametrize('delta,expected', [(0, '节点已响应'), (60_000_000_000, '节点已响应'),
                                            (60_000_000_001, '已过期'), (-1, '未通过')])
def test_boot_clock(paired, delta, expected):
    _, data = paired
    res = nodes._windows_node('demo-win', now_ns=data['received_ns'] + delta)
    assert expected in str(res)
    assert ('CPU' in str(res)) == ('已响应' in expected)


@pytest.mark.parametrize('patch', [{'state': 'unknown'}, {'host': 'other'}, {'binding': '3' * 32},
    {'received_ns': True}, {'schema': 'other'}, {'boot_id': 'other'}, {'extra': 'PRIVATE'},
    {'resources_v1': {'cpu_pct': 120}}, {'pin': 'PRIVATE'}])
def test_wrong_binding_or_data(paired, patch):
    path, data = paired
    path.write_text(json.dumps(data | patch))
    status, details = nodes._windows_node('demo-win', now_ns=data['received_ns'])
    assert '未知' in status and 'CPU' not in str(details) and 'PRIVATE' not in str(details)


def test_no_old_fallback_and_relock(env, paired, monkeypatch):
    path, data = paired
    registry = path.with_name('nodes.json')
    registry.write_text(json.dumps({'windows': {'host': 'demo-win', 'ab_node': 'test-label'}}))
    legacy = Mock(return_value=('旧身份已核实', ['旧资源']))
    monkeypatch.setattr(nodes, '_windows_snapshot', legacy)
    monkeypatch.setattr(nodes, '_presence', lambda *a, **kw: 'AB 心跳有效（1 秒前）')
    headers = admin(env)[1]
    url = '/api/parent/device-directory?scope=nodes'
    path.chmod(0o644)
    res = env.client.get(url, headers=headers)
    assert '系统状态未知' in res.text and '会话心跳有效' in res.text and 'CPU' not in res.text
    legacy.assert_not_called()
    path.chmod(0o600)
    monkeypatch.setattr(api, '_can_access_freehand', Mock(side_effect=[True, False]))
    assert env.client.get(url, headers=headers).status_code == 403
    read = Mock()
    monkeypatch.setattr(nodes, '_windows_node', read)
    monkeypatch.setattr(api, '_can_access_freehand', lambda _: False)
    assert '已响应' not in env.client.get(url, headers=headers).text
    read.assert_not_called()


def test_revoked_after_projection_before_return(env, paired, monkeypatch):
    path, data = paired
    snapshot = nodes.snapshot

    async def race(*args, **kwargs):
        result = await snapshot(*args, **kwargs)
        assert 'CPU 24%' in str(result)
        path.write_text(json.dumps(dict(schema=data['schema'], state='revoked')))
        return result

    monkeypatch.setattr(nodes, 'snapshot', race)
    res = env.client.get('/api/parent/device-directory', headers=admin(env)[1])
    assert 'CPU 24%' not in res.text and '节点已响应' not in res.text


def test_pair_only_and_bad_config_never_use_legacy(env, paired, monkeypatch):
    path, data = paired
    data = {k: data[k] for k in ('schema', 'host', 'binding', 'pin')}
    path.write_text(json.dumps(data | {'state': 'paired'}))
    assert '待采样' in str(nodes._windows_node('demo-win'))
    path.write_text(json.dumps(data | {'state': 'unknown'}))
    assert '未确认' in str(nodes._windows_node('demo-win'))
    monkeypatch.delenv('XIAOSHU_WINDOWS_NODE')
    old = Mock()
    monkeypatch.setattr(nodes, '_windows_snapshot', old)
    res = env.client.get('/api/parent/device-directory?scope=nodes', headers=admin(env)[1])
    assert '不可用' in res.text and '已响应' not in res.text
    old.assert_not_called()
