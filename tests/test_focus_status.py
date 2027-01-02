"""State, privacy and no-read checks with synthetic accounts and tasks only."""
import json

import pytest

from server import task_focus, turn_diagnostics
from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn, voice_turn  # noqa: F401
from tests.test_home_operations import local  # noqa: F401
from tests.test_task_continuity import FOCUS, ask, choose, focus_reply


STATUS = '我的跨端关注还有效吗？'


def latest(env):
    return turn_diagnostics.list_events(env.store)[0]


def block_reads(fh, monkeypatch):
    for name in ('sessions', 'session_info', 'history', 'send'):
        monkeypatch.setattr(fh, name, lambda *_: pytest.fail('must not query or send'))


def test_state_lifecycle_and_ttl(monkeypatch):
    f = task_focus.TaskFocus()
    now = [100]
    monkeypatch.setattr(f, 'now', lambda: now[0])
    info = {'id':'PRIVATE', 'updated':1}
    assert f.status('a') == ('missing', 0)
    f.set('a', info)
    now[0] += f.ttl - 1
    assert f.status('a') == ('active', 1)
    now[0] += 1
    assert not f.get('a') and f.status('a') == ('expired', 0)
    assert f.status('b') == ('missing', 0)
    f.end('a', 'cancelled')  # stale cancellation cannot change expiry
    assert f.status('a')[0] == 'expired'
    assert 'PRIVATE' not in repr(vars(f))
    now[0] += f.ttl
    assert f.status('a')[0] == 'missing'
    f.set('a', info)
    f.end('a', 'cancelled')
    assert f.status('a')[0] == 'cancelled'
    assert 'PRIVATE' not in repr(vars(f))
    f.clear('a')  # privacy lock must not be reported as explicit cancellation
    assert f.status('a')[0] == 'missing'
    f.set('a', info)
    f.end('a', 'unavailable')
    assert f.status('a')[0] == 'unavailable'
    f.reset()
    assert f.status('a')[0] == 'missing'


def test_missing_cancelled_expired_and_no_history(env, local, monkeypatch):
    token = admin(env)[0]
    f = local.fh.focus
    with connection(env) as ws:
        assert '刷新列表不会自动关注' in ask(ws, token, '我关注的任务进度如何？')
        assert latest(env)['focus_result'] == 'missing'
        choose(env, local)
        checkpoint = f.get('dad')
        assert '已关注一项' in ask(ws, token, STATUS)
        assert latest(env)['focus_result'] == 'active' and f.get('dad') is checkpoint
        assert env.client.post(FOCUS, headers=local.headers, json={'clear':local.sid}).status_code == 200
        assert '已取消' in ask(ws, token)
        assert latest(env)['focus_result'] == 'cancelled'
        choose(env, local)
        block_reads(local.fh, monkeypatch)
        until = f.get('dad').expires
        monkeypatch.setattr(f, 'now', lambda: until-15)
        assert '不到 1 分钟' in ask(ws, token, '关注还剩多久？')
        monkeypatch.setattr(f, 'now', lambda: until)
        assert '已过期' in ask(ws, token, STATUS)
        assert '已过期' in ask(ws, token)
        assert latest(env)['focus_result'] == 'expired'
    assert not env.calls and not env.store.list_turns(member_id='dad')


def test_focus_status_has_no_source_or_dialogue_in_diagnostics(env, local, monkeypatch):
    choose(env, local)
    turn_diagnostics.set_text_enabled(env.store, True)
    token, headers = admin(env)
    with connection(env) as ws:
        assert '记录' in ask(ws, token)
        assert latest(env)['focus_result'] == 'read_ok'
        block_reads(local.fh, monkeypatch)
        response = focus_reply(text_turn(ws, STATUS, advanced_token=token))
        assert response['focus_notice'] and response['card'] is None
        assert '已关注' in response['text']
        assert '已关注' in focus_reply(voice_turn(env, ws, STATUS, member='dad', token=token))['text']
        assert '已关注' not in focus_reply(voice_turn(env, ws, STATUS, token=token))['text']
    events = env.client.get('/api/parent/advanced/turn_diagnostics', headers=headers).json()['events']
    assert [e['focus_result'] for e in events[:4]] == ['identity','active','active','read_ok']
    assert [e['input'] for e in events[:4]] == ['voice','voice','text','text']
    for e in events[:4]:
        assert set(e) == {'id','ts','member_id','intent','input','focus_result','outcome'}
        data = json.dumps(e, ensure_ascii=False)
        assert all(x not in data for x in (STATUS, response['text'], local.sid, token, 'SECRET', '/demo'))


def test_denial_does_not_even_check_selection(env, local, monkeypatch):
    choose(env, local)
    token = admin(env)[0]
    monkeypatch.setattr(local.fh.focus, 'get', lambda *_: pytest.fail('looked at private focus'))
    for kind, grant, expected in [('phone', '', 'unlock'), ('pad', token, 'terminal')]:
        with connection(env, kind=kind) as ws:
            assert '已关注' not in ask(ws, grant, STATUS)
        assert latest(env)['focus_result'] == expected


def test_unavailable_is_not_mislabeled_as_cancellation(env, local):
    choose(env, local)
    token = admin(env)[0]
    local.fh.projects.clear()
    with connection(env) as ws:
        assert '原会话已不可用' in ask(ws, token)
        assert '原会话已不可用' in ask(ws, token, STATUS)
        assert latest(env)['focus_result'] == 'unavailable'


@pytest.mark.parametrize('block, hint', [
    ('member_tasks', '模型与工具权限'), ('role_tasks', '角色与技能'), ('personal', '个人对话'),
])
def test_denial_points_to_actual_control_without_checking_focus(env, local, monkeypatch, block, hint):
    token, headers = admin(env)
    if block == 'member_tasks':
        env.store.set_member_agent_policy('dad', allow_node_tasks=False)
    elif block == 'role_tasks':
        path = '/api/parent/advanced/role_workflows/parent'
        assert env.client.post(path, headers=headers, json={'workflow':'local_readonly'}).status_code == 200
    else:
        monkeypatch.setattr(env.rt.controls, 'family_daily_mode', False)
    block_reads(local.fh, monkeypatch)
    monkeypatch.setattr(local.fh.focus, 'get', lambda *_: pytest.fail('looked at focus'))
    with connection(env) as ws:
        assert hint in ask(ws, token, '我关注的任务进度如何？')
        assert latest(env)['focus_result'] == block
        assert hint not in ask(ws, '', STATUS)
        assert latest(env)['focus_result'] == 'unlock'
