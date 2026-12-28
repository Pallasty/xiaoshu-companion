"""Isolated workstation observations: no real SSH, secrets or network."""
import json
from unittest.mock import Mock

import pytest

from server import node_directory as nodes
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401


@pytest.fixture
def sample(tmp_path, monkeypatch):
    registry = tmp_path / 'nodes.json'
    registry.write_text(json.dumps({'windows': {'host': 'demo-win', 'ab_node': 'demo-win',
                                               'addresses': ['10.1.2.3', '192.168.2.3']}}))
    registry.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_NODE_REGISTRY', str(registry))
    path = tmp_path / 'observation.json'
    monkeypatch.setenv('XIAOSHU_WINDOWS_SNAPSHOT', str(path))
    return path, dict(host='DEMO-WIN', node='demo-win', sampled_at=1000, state='verified', ab_process=True)


@pytest.mark.parametrize('delta,valid', [(-1, False), (0, True), (60, True), (61, False)])
def test_window(sample, delta, valid):
    path, data = sample
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    result = nodes._windows_snapshot('demo-win', 'demo-win', now=1000 + delta)
    assert ('已核实' in result[0]) is valid
    assert '在线' not in result[0]


@pytest.mark.parametrize('patch', [{'host':'other'}, {'node':'demo-win-x'}, {'ab_process':1},
                                   {'state':'unreachable'}, {'extra':'private'}, {'sampled_at':True}])
def test_reject_unbound(sample, patch):
    path, data = sample
    path.write_text(json.dumps(data | patch))
    path.chmod(0o600)
    result = nodes._windows_snapshot('demo-win', 'demo-win', now=1000)
    assert '已核实' not in result[0] and 'private' not in str(result)


def test_no_access_no_snapshot(sample, env, monkeypatch):
    from server import app as api
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: False)
    read = Mock(return_value='已核实')
    monkeypatch.setattr(nodes, '_windows_snapshot', read)
    url = '/api/parent/device-directory?scope=nodes'
    response = env.client.get(url, headers=admin(env)[1])
    assert response.status_code == 200 and '已核实' not in response.text
    read.assert_not_called()


def test_collector_replaces_success_on_failure(sample, monkeypatch):
    from scripts import windows_snapshot as collect
    import subprocess
    path, _ = sample
    monkeypatch.setattr(collect.time, 'time', lambda: 1000)
    args = ('demo-win', 'demo-win', path)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b'{"host":"DEMO-WIN","ab_process":true}'))
    monkeypatch.setattr(collect.subprocess, 'run', run)
    assert collect.collect(*args)
    argv = run.call_args.args[0]
    assert '-oStrictHostKeyChecking=yes' in argv and '-oBatchMode=yes' in argv
    assert argv[-2] == 'demo-win' and path.stat().st_mode & 0o777 == 0o600
    assert '已核实' in nodes._windows_snapshot(*args[:2], now=1000)[0]
    run.side_effect = subprocess.TimeoutExpired('ssh', 8)
    assert not collect.collect(*args)
    assert '已核实' not in nodes._windows_snapshot(*args[:2], now=1000)[0]


@pytest.mark.parametrize('payload', [b'{"host":"other","ab_process":true}', b'not json',
                                     b'{"host":"demo-win","ab_process":"true"}'])
def test_collector_invalid_reply(sample, monkeypatch, payload):
    from scripts import windows_snapshot as collect
    import subprocess
    path, _ = sample
    monkeypatch.setattr(collect.subprocess, 'run', Mock(return_value=subprocess.CompletedProcess([], 0, payload)))
    assert not collect.collect('demo-win', 'demo-win', path)
    assert json.loads(path.read_bytes())['state'] != 'verified'


def test_directory_fresh_system_does_not_invent_ab(sample, env, monkeypatch):
    import time
    from server import app as api
    path, data = sample
    path.write_text(json.dumps(data | {'sampled_at': int(time.time()), 'ab_process': False}))
    path.chmod(0o600)
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: True)
    monkeypatch.setattr(nodes, '_presence', lambda *a, **kw: 'AB 无匹配心跳')
    url = '/api/parent/device-directory?scope=nodes'
    row, = env.client.get(url, headers=admin(env)[1]).json()['entries']
    assert '已核实' in row['status']
    assert 'AB 无匹配心跳' in row['capabilities']
    assert '未检测到 AB 进程' in str(row)


def test_concurrent_collector_does_not_start_second_probe(sample, monkeypatch):
    from scripts import windows_snapshot as collect
    import fcntl
    path, _ = sample
    probe = Mock(return_value=True)
    monkeypatch.setattr(collect, '_probe', probe)
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            collect.collect('demo-win', 'demo-win', path)
    probe.assert_not_called()
    assert not path.exists()


def test_entrypoint_to_directory_and_failed_refresh(sample, env, monkeypatch):
    import subprocess
    from scripts import windows_snapshot as collect
    from server import app as api
    path, _ = sample
    output = path.with_name('windows-snapshot.json')
    monkeypatch.setenv('XIAOSHU_WINDOWS_SNAPSHOT', str(output))
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: True)
    monkeypatch.setattr(nodes, '_presence', lambda *a, **kw: 'AB 无匹配心跳')
    url = '/api/parent/device-directory?scope=nodes'
    headers = admin(env)[1]
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b'{"host":"DEMO-WIN","ab_process":true}'))
    monkeypatch.setattr(collect.subprocess, 'run', run)
    assert collect.main() == 0
    row, = env.client.get(url, headers=headers).json()['entries']
    assert '已核实' in row['status'] and '检测到 AB 进程' in row['capabilities']
    assert 'AB 无匹配心跳' in row['capabilities']
    run.side_effect = subprocess.TimeoutExpired('ssh', 10)
    assert collect.main() == 1
    row, = env.client.get(url, headers=headers).json()['entries']
    assert '未知' in row['status'] and '已核实' not in str(row)
    assert run.call_count == 2
