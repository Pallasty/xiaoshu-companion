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


@pytest.mark.parametrize('query', [
    '小舒，帮我看看刚才那个任务做到哪一步了？', '我关注的任务做完了没？',
    '之前那项任务还有在跑吗', '刚刚那个任务有新消息吗？', '我关注的 Freehand 会话有更新吗',
    '上次那个任务现在什么情况？', '小舒，查一下我关注的任务',
])
def test_conversational_task_requests(query):
    from server.task_focus import is_followup
    assert is_followup(query)


@pytest.mark.parametrize('query', ['做完了吗？', '那现在呢？', '我关注的任务继续执行',
                                   '帮我看看刚才那道题', '怎么让刚才那个任务停下来？'])
def test_not_a_standalone_task_request(query):
    from server.task_focus import is_followup
    assert not is_followup(query)


def focus_reply(events):
    reply, = [e for e in events if e.get('decision') == 'freehand_sessions']
    return reply


def test_phone_short_questions_compare_with_previous_answer(env, local, monkeypatch):
    from tests.test_daily_readonly_role_workflows import voice_turn
    ts = int(local.journal.stat().st_mtime) - 300
    os.utime(local.journal, (ts, ts))
    choose(env, local)
    token = admin(env)[0]
    os.utime(local.journal, (ts + 60, ts + 60))
    monkeypatch.setattr(local.fh, 'sessions', lambda: pytest.fail('do not list other tasks'))
    with connection(env) as ws:
        first = focus_reply(text_turn(ws, '刚才那个任务怎么样了？', advanced_token=token))
        assert '自关注后有新记录' in first['text']
        assert first['card']['kind'] == 'task_focus'
        assert '最近记录' in str(first['card']) and '尚未确认' in str(first['card'])
        assert not any(x in str(first) for x in (local.sid, 'SECRET', '/demo', '任务跟踪'))
        # The microphone sends an interrupt before the actual audio turn.
        ws.send_json({'type': 'interrupt'})
        assert ws.receive_json()['state'] == 'listening'
        second = focus_reply(voice_turn(env, ws, '那现在呢？', member='dad', token=token))
        assert '上次查询后未见新记录' in second['text']
        os.utime(local.journal, (ts + 120, ts + 120))
        assert '上次查询后有新记录' in ask(ws, token, '再查这项任务的进度')
        assert ask(ws, token, '做完了吗？').startswith('还不能确认')
    # Another terminal starts from the original focus, not this phone's most recent read.
    with connection(env) as other:
        assert '自关注后有新记录' in ask(other, token)
    assert not env.calls and not env.store.list_turns(member_id='dad')
    env.external.assert_not_awaited()


def test_short_question_does_not_outlive_topic(env, local):
    choose(env, local)
    token = admin(env)[0]
    with connection(env) as ws:
        assert '未见新记录' in ask(ws, token)
        text_turn(ws, '给我讲一个小故事', advanced_token=token)
        events = text_turn(ws, '那现在呢？', advanced_token=token)
        assert all(e.get('decision') != 'freehand_sessions' for e in events)


@pytest.mark.parametrize('change', ['cancel', 'replace', 'expire', 'revoke'])
def test_refresh_cannot_silently_change_target(env, local, monkeypatch, change):
    choose(env, local)
    token = admin(env)[0]
    with connection(env) as ws:
        assert '未见新记录' in ask(ws, token)
        if change == 'cancel':
            local.fh.focus.clear('dad')
        elif change == 'replace':
            choose(env, local)
        elif change == 'expire':
            monkeypatch.setattr(local.fh.focus, 'now', lambda: float('inf'))
        else:
            env.rt.revoke_advanced_token(token)
        monkeypatch.setattr(local.fh, 'session_info', lambda *_: pytest.fail('unexpected read'))
        reply = focus_reply(text_turn(ws, '再查这项任务的进度', advanced_token=token))
        assert reply['card'] is None and '记录' not in reply['text']
    assert not env.calls


def test_short_question_timeout_and_timestamp_rollback():
    from server import task_focus as focus
    ref = focus.Checkpoint('demo', 100, 2000)
    last = focus.LastAnswer(ref, 200, focus.time.monotonic() - 121)
    assert not focus.continues_answer('那现在呢？', last)
    text, card = focus.answer('刚才那个任务怎么样了？', ref, {'activity': 'idle', 'updated': 110}, last)
    assert '无法判断' in text and '不一定' in text and '尚未确认' in str(card)
    for activity in ('idle', 'running', 'unknown'):
        text, _ = focus.answer('之前那项任务好了吗？', ref, {'activity': activity, 'updated': 210}, last)
        assert text.startswith('还不能确认') and '有新记录' in text
