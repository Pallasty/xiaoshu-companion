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


@pytest.fixture
def metrics():
    return {'cpu_pct': 17, 'memory_mib': [1536, 8192], 'disk_mib': [0, 102400],
            'uptime_s': 7265, 'gpus': [[0, 100, 4096, 8192], [2, 0, 512, 8192]]}


def test_windows_metrics_from_probe_to_directory(sample, metrics, env, monkeypatch):
    import base64
    import subprocess
    from scripts import windows_snapshot as collector
    from server import app as api
    path, _ = sample
    monkeypatch.setenv('XIAOSHU_WINDOWS_SNAPSHOT', str(path.with_name('windows-snapshot.json')))
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: True)
    monkeypatch.setattr(nodes, '_presence', lambda *a, **kw: 'AB 无匹配心跳')
    data = {'host': 'DEMO-WIN', 'ab_process': False, 'resources_v1': metrics}
    run = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(data).encode()))
    monkeypatch.setattr(collector.subprocess, 'run', run)
    assert collector.main() == 0
    cmd = run.call_args.args[0][-1]
    assert len(cmd) < 8000 and 'Get-CimInstance' in base64.b64decode(cmd.split()[-1]).decode('utf-16-le')
    url = '/api/parent/device-directory?scope=nodes'
    headers = admin(env)[1]
    row, = env.client.get(url, headers=headers).json()['entries']
    assert row['capabilities'] == [
        'AB 无匹配心跳', '未检测到 AB 进程', 'CPU 17%', '内存可用 1.5/8.0 GiB',
        '系统盘可用 0.0/100.0 GiB', '运行 2 小时 1 分钟',
        'GPU 0 100% · 显存可用 4.0/8.0 GiB', 'GPU 2 0% · 显存可用 0.5/8.0 GiB']
    assert '在线' not in row['status']
    monkeypatch.setattr(api, '_can_access_freehand', Mock(side_effect=[True, False]))
    denied = env.client.get(url, headers=headers)
    assert denied.status_code == 403 and 'GPU' not in denied.text
    run.assert_called_once()


@pytest.mark.parametrize('bad', [None, [], {'extra': 'PRIVATE'}, {'cpu_pct': True}, {'cpu_pct': 101},
    {'memory_mib': [3, 2]}, {'disk_mib': [0, 0]}, {'uptime_s': -1}, {'gpus': 'PRIVATE'},
    {'gpus': [[0, 50, 1, 0]]}, {'gpus': [[0, 10, 1, 2], [0, 90, 0, 2]]},
    {'gpus': [[0, 101, 1, 2]]}, {'gpus': [[0, 50, 1]]}, {'gpus': [[True, 50, 0, 2]]}])
def test_reject_invalid_windows_metrics(sample, bad, monkeypatch):
    import subprocess
    from scripts import windows_snapshot as collector
    path, data = sample
    path.write_text(json.dumps(data | {'resources_v1': bad}))
    path.chmod(0o600)
    result = nodes._windows_snapshot('demo-win', 'demo-win', now=1000)
    assert '已核实' not in result[0] and 'PRIVATE' not in str(result)
    reply = {'host': 'demo-win', 'ab_process': True, 'resources_v1': bad}
    monkeypatch.setattr(collector.subprocess, 'run', Mock(return_value=subprocess.CompletedProcess(
        [], 0, json.dumps(reply).encode())))
    assert not collector.collect('demo-win', 'demo-win', path)
    assert 'resources_v1' not in json.loads(path.read_bytes())


@pytest.mark.parametrize('partial', [{}, {'cpu_pct': 0}])
def test_partial_and_expired_metrics(sample, partial):
    path, data = sample
    path.write_text(json.dumps(data | {'resources_v1': partial}))
    path.chmod(0o600)
    result = nodes._windows_snapshot('demo-win', 'demo-win', now=1060)
    assert '已核实' in result[0] and ('CPU 0%' in str(result)) == bool(partial)
    assert 'GiB' not in str(result)
    expired = nodes._windows_snapshot('demo-win', 'demo-win', now=1061)
    assert '过期' in str(expired) and 'CPU' not in str(expired) and '进程' not in str(expired)
