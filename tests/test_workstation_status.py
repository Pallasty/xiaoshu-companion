"""Bound, synthetic AB presence and management inventory; no LAN traffic."""
import json
import sqlite3

import pytest

from server import node_directory as nodes
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401


@pytest.fixture
def workstation(tmp_path, monkeypatch):
    db = tmp_path / 'state.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE agent_presence(session_id TEXT, node TEXT, last_heartbeat_at INTEGER)')
        conn.executemany('INSERT INTO agent_presence VALUES (?,?,?)', [
            ('secret', 'demo-win-extra', 999), ('private', 'other', 1000)])
    monkeypatch.setenv('XIAOSHU_PRESENCE_DB', str(db))
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps({'windows': {'host': 'demo-win', 'ab_node': 'demo-win',
        'addresses': ['10.1.2.3', '192.168.2.3'], 'management_ip': '192.168.2.18'}}))
    path.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_NODE_REGISTRY', str(path))
    return db, path


@pytest.mark.parametrize('ts,expected', [(None, '无匹配'), (0, '无匹配'), (940, '有效'),
                                        (939, '过期'), (1001, '异常'), (1000000, '异常')])
def test_exact_node_and_seconds(workstation, ts, expected):
    db, _ = workstation
    with sqlite3.connect(db) as conn:
        conn.execute('INSERT INTO agent_presence VALUES (?,?,?)', ('hidden', 'demo-win', ts))
    result = nodes._presence('demo-win', now=1000)
    assert expected in result and 'hidden' not in result
    assert '在线' not in result


def test_windows_only_discloses_parent_projection(env, workstation):
    path = '/api/parent/device-directory?scope=nodes'
    assert env.client.get(path).status_code == 403
    response = env.client.get(path, headers=admin(env)[1])
    row, = response.json()['entries']
    assert row['addresses'] == ['10.1.2.3', '192.168.2.3']
    assert row['management_ip'] == '192.168.2.18'
    assert '未知' in row['status'] and '在线' not in row['status']
    assert 'secret' not in response.text and 'state.db' not in response.text
    env.inventory.assert_not_awaited()
    env.control.assert_not_awaited()


@pytest.mark.parametrize('bad', ['10.1.2.3', '127.0.0.1', 'https://10.1.1.1', '8.8.8.8', 12, None])
def test_management_not_a_system_address(workstation, bad):
    _, path = workstation
    obj = json.loads(path.read_text())
    obj['windows']['management_ip'] = bad
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        nodes._registry(path)


@pytest.mark.parametrize('scope', ['nodes', 'all'])
def test_presence_policy_and_revocation(env, workstation, monkeypatch, scope):
    from server import app as api
    from unittest.mock import Mock
    endpoint = '/api/parent/device-directory?scope=' + scope
    headers = admin(env)[1]
    probe = Mock(return_value='AB 心跳有效（1 秒前）')
    monkeypatch.setattr(nodes, '_presence', probe)
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: False)
    response = env.client.get(endpoint, headers=headers)
    assert response.status_code == 200 and '心跳有效' not in response.text
    probe.assert_not_called()
    monkeypatch.setattr(api, '_can_access_freehand', lambda member: True)
    response = env.client.get(endpoint, headers=headers)
    assert '心跳有效' in response.text and '系统状态未知' in response.text
    assert probe.call_args.args == ('demo-win',)
    monkeypatch.setattr(api, '_can_access_freehand', Mock(side_effect=[True, False]))
    response = env.client.get(endpoint, headers=headers)
    assert response.status_code == 403 and '心跳有效' not in response.text


def test_no_implicit_db_or_created_file(tmp_path, monkeypatch):
    missing = tmp_path / 'missing.db'
    monkeypatch.setenv('XIAOSHU_PRESENCE_DB', str(missing))
    assert '不可用' in nodes._presence('demo-win', now=1000)
    assert not missing.exists()
