"""Only synthetic journals, grants, and streams; no desktop agent is dispatched."""
import os
from unittest.mock import AsyncMock

import pytest

from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn  # noqa: F401
from tests.test_family_privacy_lock import lock
from tests.test_home_operations import local  # noqa: F401

FOCUS = '/api/parent/freehand/focus'


def choose(env, local):
    res = env.client.post(FOCUS, headers=local.headers, json={'sid': local.sid})
    assert res.status_code == 200
    assert res.json()['sid'] == local.sid and 'SECRET' not in res.text


def ask(ws, token, query='刚才那个任务现在怎么样了？'):
    events = text_turn(ws, query, advanced_token=token)
    return next(e['text'] for e in events if e.get('decision') == 'freehand_sessions')


def test_no_implicit_fallback_even_with_one_session(env, local):
    with connection(env) as ws:
        assert '跨端关注' in ask(ws, admin(env)[0])
    assert not env.calls and not env.store.list_turns(member_id='dad')


def test_second_grant_live_read_not_history_or_dispatch(env, local, monkeypatch):
    send = AsyncMock()
    monkeypatch.setattr(local.fh, 'send', send)
    choose(env, local)
    token, headers = admin(env)
    assert env.client.get(local.path, headers=headers).json()['focus'] == local.sid
    with connection(env) as ws:
        assert '解锁' in ask(ws, '')
        assert '未见新记录' in ask(ws, token)
        ts = int(local.journal.stat().st_mtime) + 5
        os.utime(local.journal, (ts, ts))
        reply = ask(ws, token, '小舒，刚才那个 Freehand 任务进展如何？')
        assert '有新记录' in reply and '状态未确认' in reply
        assert not any(x in reply for x in ('SECRET', local.sid, '任务跟踪', '进行中'))
    assert not env.calls and not env.store.list_turns(member_id='dad')
    send.assert_not_awaited()
    env.external.assert_not_awaited()


def test_lock_removes_reference_even_after_new_grant(env, local):
    choose(env, local)
    with connection(env) as ws:
        lock(ws)
    assert local.fh.focus.get('dad') is None
    assert env.client.post(FOCUS, headers=admin(env)[1], json={'sid': local.sid}).status_code == 403


def test_not_shared_not_other_member(env, local):
    choose(env, local)
    token = admin(env)[0]
    for params in ({'member':'child'}, {'kind':'pad'}):
        with connection(env, **params) as ws:
            assert '未见新记录' not in ask(ws, token)
    assert local.fh.focus.get('child') is None


def test_no_stale_answer_or_substitute_after_visibility_change(env, local):
    choose(env, local)
    local.fh.projects.clear()
    with connection(env) as ws:
        assert '不可用' in ask(ws, admin(env)[0])
    assert local.fh.focus.get('dad') is None
    assert env.client.post(FOCUS, headers=local.headers, json={'sid': local.sid}).status_code == 404


def test_revoke_during_lookup(env, local, monkeypatch):
    choose(env, local)
    token = admin(env)[0]
    original = local.fh.session_info
    def revoke(sid):
        env.rt.revoke_advanced_token(token)
        return original(sid)
    monkeypatch.setattr(local.fh, 'session_info', revoke)
    with connection(env) as ws:
        assert '解锁' in ask(ws, token)


def test_expire_and_clear_invalidates_confirm(env, local, monkeypatch):
    choose(env, local)
    send = AsyncMock()
    monkeypatch.setattr(local.fh, 'send', send)
    path = local.path + '/' + local.sid + '/message'
    post = env.client.post
    data = {'text':'只汇报进度'}
    ticket = post(path+'/prepare', headers=local.headers, json=data).json()['ticket']
    assert post(FOCUS, headers=local.headers, json={'clear':local.sid}).status_code == 200
    assert post(path, headers=local.headers, json=dict(data,ticket=ticket,confirm=True)).status_code == 409
    send.assert_not_awaited()
    choose(env, local)
    monkeypatch.setattr(local.fh.focus, 'now', lambda: float('inf'))
    with connection(env) as ws:
        assert '跨端关注' in ask(ws, admin(env)[0])


@pytest.mark.parametrize('data', [{}, {'sid': '../outside'}, {'clear': True}, {'sid':[], 'clear':'bad'}])
def test_no_anonymous_or_invalid_focus(env, local, data):
    assert env.client.post(FOCUS, json=data).status_code == 403
    assert env.client.post(FOCUS, headers=local.headers, json=data).status_code in (400,404)


def test_voice_and_restricted_voice(env, local):
    from tests.test_daily_readonly_role_workflows import voice_turn
    choose(env, local)
    with connection(env) as ws:
        token = admin(env)[0]
        accepted = voice_turn(env, ws, '刚才那个任务现在怎么样了？', member='dad', token=token)
        assert any('未见新记录' in e.get('text','') for e in accepted)
        restricted = voice_turn(env, ws, '刚才那个任务现在怎么样了？', token=token)
        assert not any('未见新记录' in e.get('text','') for e in restricted)
    assert not env.calls and not env.store.list_turns(member_id='dad')


def test_reselect_during_lookup_never_reuses_previous_result(env, local, monkeypatch):
    choose(env, local)
    original = local.fh.session_info
    def change(sid):
        info = original(sid)
        local.fh.focus.set('dad', info)
        return info
    monkeypatch.setattr(local.fh, 'session_info', change)
    with connection(env) as ws:
        assert '已变更' in ask(ws, admin(env)[0])


def test_workflow_disabled_after_selection(env, local):
    from tests.test_phase1_workflow_boundaries import configure
    choose(env, local)
    configure(env, workflow='conversation')
    assert env.client.get(local.path, headers=local.headers).status_code == 403
    assert env.client.post(FOCUS, headers=local.headers, json={'sid': local.sid}).status_code == 403
    with connection(env) as ws:
        assert '节点任务' in ask(ws, admin(env)[0])


def test_no_focus_leak_when_session_loses_visibility(env, local):
    choose(env, local)
    local.fh.projects.clear()
    data = env.client.get(local.path, headers=local.headers).json()
    assert local.sid not in str(data) and data['focus_unavailable']
