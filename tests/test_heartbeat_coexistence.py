"""No live Freehand, AB, members or device access."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from server import task_broker as transport
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401

BASE = '/api/parent/freehand'
BIND = BASE + '/heartbeat/binding'
READ = BASE + '/heartbeat'


@pytest.fixture
def pair(env, monkeypatch):
    monkeypatch.setenv('XIAOSHU_TASK_VIEW', '/run/tasks')
    monkeypatch.setenv('XIAOSHU_HEARTBEAT_VIEW', '/run/heartbeat')
    paths = {'XIAOSHU_TASK_VIEW': Path('/run/tasks/tasks-v2-' + 'a'*32 + '.sock'),
             'XIAOSHU_HEARTBEAT_VIEW': Path('/run/heartbeat/heartbeat-v2-' + 'b'*32 + '.sock')}
    monkeypatch.setattr(transport, 'endpoint', lambda view=transport.VIEW: paths[view])
    monkeypatch.setattr(env.rt, 'freehand_sessions', transport.TaskClient())
    monkeypatch.setattr(env.rt, 'heartbeat_client', None, raising=False)
    return paths, admin(env)[1]


def test_no_implicit_attachment(env):
    assert env.client.get(BIND, headers=admin(env)[1]).status_code == 503
    assert b'id="hbOpen" hidden' in env.client.get('/').content


def test_separate_client_and_generation(env, pair, monkeypatch):
    paths, grant = pair
    task = env.rt.freehand_sessions
    assert env.client.get(BIND).status_code == 403
    binding = env.client.get(BIND, headers=grant)
    assert binding.status_code == 200 and binding.headers['cache-control'] == 'no-store'
    ref = binding.json()['reference']
    legacy = env.client.get(BASE + '/binding', headers=grant).json()['reference']
    assert ref != legacy and env.rt.freehand_sessions is task
    old = env.rt.heartbeat_client
    op = Mock(return_value={'heartbeat': None})
    monkeypatch.setattr(transport, 'call', op)
    def read(reference):
        return env.client.post(READ, headers=grant, json={'reference': reference})
    assert read(legacy).status_code == 409
    op.assert_not_called()
    assert read(ref).json()['heartbeat'] is None
    assert op.call_args.args == (old.path, 'heartbeat')
    paths['XIAOSHU_HEARTBEAT_VIEW'] = Path('/run/heartbeat/heartbeat-v2-' + 'c'*32 + '.sock')
    assert env.client.get(BIND, headers=grant).json()['reference'] != ref
    assert read(ref).status_code == 409 and env.rt.freehand_sessions is task
    op.assert_called_once()


@pytest.mark.parametrize('change', ['relock', 'replace', 'remove', 'swap_socket'])
def test_do_not_deliver_late_result(env, pair, monkeypatch, change):
    paths, grant = pair
    ref = env.client.get(BIND, headers=grant).json()['reference']
    task = env.rt.freehand_sessions
    def late(*args, **kwargs):
        if change == 'relock':
            env.store.set_setting('privacy_lock:dad', '1')
        elif change == 'replace':
            env.rt.heartbeat_client = object()
        elif change == 'remove':
            del paths['XIAOSHU_HEARTBEAT_VIEW']
        else:
            paths['XIAOSHU_HEARTBEAT_VIEW'] = Path('/run/heartbeat/heartbeat-v2-' + 'c'*32 + '.sock')
        return {'heartbeat': 10}
    monkeypatch.setattr(transport, 'call', late)
    response = env.client.post(READ, headers=grant, json={'reference': ref})
    assert response.status_code in (403, 503) and 'checked_at' not in response.text
    assert env.rt.freehand_sessions is task


@pytest.mark.parametrize('invalid', ['task_socket', 'same_generation', 'no_view', 'private_home'])
def test_wrong_heartbeat_boundary_never_replaces_tasks(env, pair, monkeypatch, invalid):
    paths, grant = pair
    task = env.rt.freehand_sessions
    if invalid == 'task_socket':
        paths['XIAOSHU_HEARTBEAT_VIEW'] = task.path
    elif invalid == 'same_generation':
        paths['XIAOSHU_HEARTBEAT_VIEW'] = Path('/run/heartbeat/heartbeat-v2-' + task.generation + '.sock')
    elif invalid == 'no_view':
        del paths['XIAOSHU_HEARTBEAT_VIEW']
    else:
        monkeypatch.setenv('AGENT_BRIDGE_DB', 'private')
    assert env.client.get(BIND, headers=grant).status_code == 503
    assert env.rt.heartbeat_client is None and env.rt.freehand_sessions is task


@pytest.mark.parametrize('task_ack, beat_ack', [(False, True), (True, False), (True, True)])
def test_revoke_attempts_both_and_reports_missing_ack(env, pair, monkeypatch, task_ack, beat_ack):
    _, grant = pair
    assert env.client.get(BIND, headers=grant).status_code == 200
    task, beat = Mock(return_value=task_ack), Mock(return_value=beat_ack)
    monkeypatch.setattr(env.rt.freehand_sessions, 'revoke', task)
    monkeypatch.setattr(env.rt.heartbeat_client, 'revoke', beat)
    locked = env.client.post('/api/parent/advanced/lock', headers=grant, json={})
    assert locked.json()['broker_revoked'] is (task_ack and beat_ack)
    task.assert_called_once()
    beat.assert_called_once()
    assert env.client.get(BIND, headers=grant).status_code == 403


def test_task_binding_cannot_switch_to_heartbeat(env, pair):
    paths, grant = pair
    task = env.rt.freehand_sessions
    paths['XIAOSHU_TASK_VIEW'] = paths['XIAOSHU_HEARTBEAT_VIEW']
    assert env.client.get(BASE + '/binding', headers=grant).status_code == 503
    assert env.rt.freehand_sessions is task


def test_no_node_permission_no_binding(env, pair):
    _, grant = pair
    env.store.set_member_agent_policy('dad', allow_node_tasks=False)
    assert env.client.get(BIND, headers=grant).status_code == 403
    assert env.rt.heartbeat_client is None
