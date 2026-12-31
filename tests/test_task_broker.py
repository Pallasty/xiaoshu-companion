"""Synthetic projects and private fixture journals only."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.verify_task_boundary import seed, SID, OTHER
from server import app as api
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401

TASK = '/api/parent/node_tasks'
FH = '/api/parent/freehand/sessions'


def test_tasks_bound_to_grant_without_optional_member_id(env, monkeypatch):
    grant = admin(env)[1]
    query = Mock(return_value={'ok': True})
    monkeypatch.setattr(api, 'query_node_tasks', query)
    assert env.client.get(TASK + '?member_id=mom', headers=grant).status_code == 403
    env.store.set_setting('privacy_lock:dad', '1')
    assert env.client.get(TASK, headers=grant).status_code == 403
    query.assert_not_called()


def test_relock_while_reading(env, monkeypatch):
    def lock(**kwargs):
        env.store.set_setting('privacy_lock:dad', '1')
        return {'ok': True, 'secret':'HIDDEN'}
    monkeypatch.setattr(api, 'query_node_tasks', lock)
    response = env.client.get(TASK, headers=admin(env)[1])
    assert response.status_code == 403 and 'HIDDEN' not in response.text


@pytest.fixture
def broker(tmp_path):
    from scripts.task_broker import Broker
    seed(tmp_path)
    return Broker(tmp_path, {'/demo'})


def test_project_projection_and_history(broker):
    snap = broker.handle({'op':'tasks', 'limit':10})
    assert len(snap['active_sessions']) == 1 and len(snap['recent_sessions']) == 2
    assert len(snap['online_presence']) == 1 and snap['recent_plans'] == []
    assert not any(x in json.dumps(snap) for x in ['HIDDEN', '/demo', '12345', 'db_path'])
    rows = broker.handle({'op':'sessions'})
    assert [r['id'] for r in rows] == [SID]
    history = broker.handle({'op':'history', 'sid':SID, 'before':0})
    assert len(history['messages']) == 60 and history['before'] == 2
    older = broker.handle({'op':'history', 'sid':SID, 'before':2})
    assert len(older['messages']) == 2 and 'HIDDEN' not in json.dumps(older)


@pytest.mark.parametrize('data', [dict(op='sessions', project='/demo-private'), dict(op='send'),
                                  dict(op='history', sid=OTHER, before=0), dict(op='info', sid='../bad'),
                                  dict(op='history', sid=SID, before=True), dict(op='tasks', limit=-1)])
def test_deny_unexpected_requests(broker, data):
    with pytest.raises(ValueError):
        broker.handle(data)


def test_simulation_expiry_and_replay(broker, monkeypatch):
    from scripts import task_broker
    now = [100]
    monkeypatch.setattr(task_broker, 'clock', lambda: now[0])
    proposal = dict(op='prepare', sid=SID, text='hello', ref='a'*64)
    execute = dict(proposal, op='simulate')
    assert broker.handle(execute) == 'rejected'
    assert broker.handle(proposal) == 'prepared'
    assert broker.handle(dict(execute, text='changed')) == 'rejected'
    assert broker.handle(execute) == 'rejected'
    with pytest.raises(ValueError):
        broker.handle(proposal)
    assert broker.handle(dict(proposal, ref='b'*64)) == 'prepared'
    now[0] += 45
    assert broker.handle(dict(execute, ref='b'*64)) == 'rejected'
    with pytest.raises(ValueError):
        broker.handle(dict(proposal, ref='c'*64, text='/command'))


@pytest.fixture
def remote(broker, env, monkeypatch):
    from server import task_broker as transport
    from server.freehand_sessions import FreehandSessions
    monkeypatch.setenv('XIAOSHU_TASK_VIEW', '/run/synthetic')
    monkeypatch.setattr(transport, 'endpoint', lambda view: Path('/run/synthetic/test.sock'))
    monkeypatch.setattr(transport, 'call', lambda path, op, **kw: broker.handle(dict(op=op, **kw)))
    client = FreehandSessions.configured()
    monkeypatch.setattr(env.rt, 'freehand_sessions', client)
    return client


def test_parent_http_and_focus(env, remote):
    grant = admin(env)[1]
    response = env.client.get(TASK, headers=grant)
    assert response.json()['scoped'] and response.headers['cache-control'] == 'no-store'
    assert 'HIDDEN' not in response.text and 'db_path' not in response.text
    get, post = env.client.get, env.client.post
    assert not get(FH, headers=grant).json()['can_rehearse']  # legacy stub has no broker permission flag
    assert not get(FH, headers=grant).json()['can_send']
    assert get(FH + '/' + OTHER, headers=grant).status_code == 404
    assert post('/api/parent/freehand/focus', headers=grant, json={'sid': SID}).status_code == 200
    assert get(FH, headers=grant).json()['focus'] == SID
    url = FH + '/' + SID
    assert post(url + '/message/prepare', headers=grant, json={'text':'hello'}).status_code == 409
    url += '/rehearsal'
    data = {'text': 'hello'}
    ticket = post(url + '/prepare', headers=grant, json=data).json()['ticket']
    confirmed = dict(data, ticket=ticket, confirm=True)
    assert post(url, headers=grant, json=dict(confirmed, command='other')).status_code == 400
    assert post(url, headers=grant, json=dict(confirmed, text='changed')).status_code == 409
    assert post(url.replace(SID, OTHER), headers=grant, json=confirmed).status_code == 409
    assert post(url, headers=admin(env)[1], json=confirmed).status_code == 409
    assert post(url, headers=grant, json=confirmed).json() == {'result': 'simulated', 'delivery': 'not_sent'}
    assert post(url, headers=grant, json=confirmed).status_code == 409


@pytest.mark.parametrize('stop', ['lock', 'revoke', 'focus', 'unknown', 'policy'])
def test_simulation_rechecks_permissions_and_never_retries(env, remote, monkeypatch, stop):
    grant = admin(env)[1]
    url = FH + '/' + SID + '/rehearsal'
    data = {'text': 'hello'}
    ticket = env.client.post(url + '/prepare', headers=grant, json=data).json()['ticket']
    data.update(ticket=ticket, confirm=True)
    submit = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(remote, 'simulate', submit)
    if stop == 'lock':
        env.store.set_setting('privacy_lock:dad', '1')
    elif stop == 'revoke':
        env.rt.revoke_advanced_token(grant['X-Advanced-Token'])
    elif stop == 'focus':
        remote.focus.set('dad', remote.session_info(SID))
    elif stop == 'policy':
        from tests.test_phase1_workflow_boundaries import configure
        configure(env, tools=['home_status'])
        assert env.client.get(TASK, headers=grant).status_code == 403
    response = env.client.post(url, headers=grant, json=data)
    if stop == 'unknown':
        assert response.json() == {'result': 'unknown', 'delivery': 'not_sent'}
        assert env.client.post(url, headers=grant, json=data).status_code == 409
        submit.assert_called_once()
    else:
        assert response.status_code in (403, 409)
        submit.assert_not_called()


def test_no_raw_fallback(env, tmp_path, monkeypatch):
    from server.freehand_sessions import FreehandSessions
    from server.parent_workspace import query_node_tasks
    monkeypatch.setenv('XIAOSHU_TASK_VIEW', str(tmp_path))
    with pytest.raises(RuntimeError, match='task_boundary'):
        FreehandSessions.configured()
    snap = query_node_tasks(tmp_path / 'private.db')
    assert not snap['ok'] and 'private' not in str(snap)


def test_ambiguous_project_and_linked_journals(broker, tmp_path):
    from scripts.task_broker import Broker
    with pytest.raises(ValueError):
        Broker(tmp_path, {'/a/demo', '/b/demo'})
    journal = tmp_path / 'sessions' / SID / 'log/journal.jsonl'
    (tmp_path / 'other').hardlink_to(journal)
    assert broker.handle({'op': 'sessions'}) == []
    with pytest.raises(ValueError):
        broker.handle({'op': 'history', 'sid': SID, 'before': 0})


def test_session_visibility_revoked_before_delivery(broker, tmp_path):
    data = dict(sid=SID, text='hello', ref='c'*64)
    assert broker.handle(dict(data, op='prepare')) == 'prepared'
    path = tmp_path / 'sessions' / SID / 'session.json'
    path.write_text(json.dumps(dict(id=SID, cwd='/demo-private', interactive=True)))
    with pytest.raises(ValueError):
        broker.handle(dict(data, op='simulate'))


@pytest.mark.parametrize('name', ['AGENT_BRIDGE_DB', 'XIAOSHU_FREEHAND_SEND', 'XIAOSHU_PRESENCE_DB'])
def test_forbid_credential_carryover(remote, monkeypatch, name):
    from server.task_broker import TaskClient
    monkeypatch.setenv(name, '1')
    with pytest.raises(RuntimeError, match='task_boundary'):
        TaskClient()


def test_history_change_during_read_is_hidden(broker, tmp_path, monkeypatch):
    original = broker.sessions.history

    def revoke(*args):
        result = original(*args)
        (tmp_path / 'sessions' / SID / 'session.json').write_text('{}')
        return result

    monkeypatch.setattr(broker.sessions, 'history', revoke)
    with pytest.raises(ValueError):
        broker.handle(dict(op='history', sid=SID, before=0))


def test_relock_while_waiting_for_freehand(env, remote, monkeypatch):
    def lock(*args):
        env.store.set_setting('privacy_lock:dad', '1')
        return {'messages': ['HIDDEN']}

    monkeypatch.setattr(remote, 'history', lock)
    response = env.client.get(FH + '/' + SID, headers=admin(env)[1])
    assert response.status_code == 403 and 'HIDDEN' not in response.text


def test_broker_member_policy_notifies_every_terminal(env, remote, monkeypatch):
    first = admin(env)[1]
    second = admin(env)[1]
    revoke = Mock(return_value=True)
    monkeypatch.setattr(remote, 'revoke', revoke)
    response = env.client.post('/api/household/members/dad/agent_policy', headers=first,
                               json={'allow_node_tasks': False})
    assert response.status_code == 200
    for grant in (first, second):
        revoke.assert_any_call('dad', grant['X-Advanced-Token'])
        assert env.client.get(FH, headers=grant).status_code == 403


def test_no_false_ack_when_broker_gone(env, remote, monkeypatch):
    grant = admin(env)[1]
    monkeypatch.setattr(remote, 'revoke', Mock(return_value=False))
    response = env.client.post('/api/parent/advanced/lock', headers=grant, json={})
    assert response.json() == {'ok': True, 'broker_revoked': False}
    assert env.client.get(FH, headers=grant).status_code == 403


def test_summary_uses_server_read_time_without_another_query(env, monkeypatch):
    query = Mock(return_value={'ok': True, 'active_sessions': [], 'recent_plans': [],
                               'online_presence': [{'last_heartbeat_at': 1010}], 'checked_at': 1010})
    monkeypatch.setattr(api, 'query_node_tasks', query)
    before = int(api.time.time())
    response = env.client.get(TASK + '?member_id=dad&limit=8', headers=admin(env)[1])
    assert response.status_code == 200 and response.headers['cache-control'] == 'no-store'
    assert before <= response.json()['checked_at'] <= int(api.time.time())
    assert response.json()['online_presence'] == [{'last_heartbeat_at': 1010}]
    query.assert_called_once_with(limit=8)
