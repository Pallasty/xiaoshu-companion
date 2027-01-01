"""Synthetic personal conversations. No live node, agent or journal."""
import json
import os
from unittest.mock import AsyncMock, Mock

import pytest
from server import node_directory as nodes
from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn, voice_turn  # noqa: F401
from tests.test_home_operations import local  # noqa: F401
from tests.test_task_continuity import choose


@pytest.fixture
def machines(env, tmp_path, monkeypatch):
    path = tmp_path / 'synthetic.json'
    path.write_text(json.dumps({'windows': {'host': 'secret-box', 'ab_node': 'demo'}, 'automation': {}, 'local': {}}))
    path.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_NODE_REGISTRY', str(path))
    monkeypatch.setattr(nodes, '_resources', Mock(return_value=['CPU 18%', 'SECRET']))
    monkeypatch.setattr(nodes, '_cpu', Mock(return_value='CPU 18%'))
    monkeypatch.setattr(nodes, '_presence', Mock(return_value='AB 心跳有效（4 秒前）'))
    monkeypatch.setattr(nodes, '_windows_snapshot', Mock(return_value=(
        'Windows 身份已核实（7 秒前）', ['CPU 73%', 'SECRET'])))
    monkeypatch.setattr(nodes, '_proxy_status', AsyncMock(side_effect=AssertionError('not a computer')))
    return admin(env)[0]


def ask(ws, token, text):
    reply, = [e for e in text_turn(ws, text, advanced_token=token) if e.get('decision') == 'compute_center']
    assert 'SECRET' not in str(reply) and 'secret-box' not in str(reply)
    return reply


def test_overview_then_original_task(env, machines, local, monkeypatch):
    from tests.test_task_continuity import ask as ask_task
    choose(env, local)
    ts = local.journal.stat().st_mtime + 4
    os.utime(local.journal, (ts, ts))
    monkeypatch.setattr(local.fh, 'sessions', lambda: pytest.fail('no directory scan'))
    with connection(env) as ws:
        reply = ask(ws, machines, '小舒，家里的电脑现在都在忙什么？')
        assert reply['card']['kind'] == 'compute_status'
        assert all(word in str(reply) for word in ('18%', '73%', '关注', '有新记录', '本地模型'))
        assert not any(x in str(reply) for x in (local.sid, '任务跟踪', '已完成', '在线'))
        assert '有新记录' in ask_task(ws, machines, '那我关注的任务呢？')
    assert not env.calls and not env.store.list_turns(member_id='dad')
    env.inventory.assert_not_awaited()
    nodes._proxy_status.assert_not_awaited()
    env.external.assert_not_awaited()


def test_only_requested_sources(env, machines, local, monkeypatch):
    choose(env, local)
    monkeypatch.setattr(local.fh, 'session_info', lambda *_: pytest.fail('unexpected focus lookup'))
    with connection(env) as ws:
        env.rt.ab.get_status.reset_mock()
        assert '本地模型接口可达' in ask(ws, machines, '本地模型现在能用吗？')['text']
        env.rt.ab.get_status.assert_not_awaited()
        assert '可达' in ask(ws, machines, 'Agent Bridge 现在在线吗？')['text']
        assert '尚未接入' in ask(ws, machines, 'Action-Bridge 能做什么？')['text']
        nodes._resources.assert_not_called()
        nodes._windows_snapshot.assert_not_called()
        nodes._presence.assert_not_called()
        env.rt.router.check_fast_llm_health.reset_mock()
        env.rt.ab.get_status.reset_mock()
        assert '73%' in ask(ws, machines, '那 Windows 呢？')['text']
        nodes._resources.assert_not_called()
        env.rt.ab.get_status.assert_not_awaited()
        env.rt.router.check_fast_llm_health.assert_not_awaited()
        assert '主工作站' in ask(ws, machines, '主工作站现在忙吗？')['text']
        nodes._windows_snapshot.assert_called_once()
        env.rt.ab.get_status.assert_not_awaited()
        env.rt.router.check_fast_llm_health.assert_not_awaited()
    assert not env.calls


def test_comparison_needs_two_recent_samples(env, machines):
    with connection(env) as ws:
        first = ask(ws, machines, '哪台电脑现在比较空闲？')
        assert '主工作站的 CPU 占用较低' in first['text']
        nodes._presence.assert_not_called()
        nodes._windows_snapshot.return_value = ('系统状态未知', ['系统快照已过期', 'CPU 2%'])
        reply = ask(ws, machines, '哪台电脑比较空闲？')
        assert '不能比较' in reply['text'] and '2%' not in str(reply)
        reply = ask(ws, machines, 'Windows 工作站在线吗？')
        assert '心跳' in str(reply) and '未确认' in reply['text'] and '在线' not in str(reply)
        assert '2%' not in str(reply)
    nodes._resources.assert_not_called()


def test_unavailable_and_denied(env, machines, monkeypatch):
    monkeypatch.delenv('XIAOSHU_NODE_REGISTRY')
    with connection(env) as ws:
        assert ask(ws, '', '家里电脑怎么样了？')['card'] is None
        nodes._cpu.assert_not_called()
        nodes._resources.assert_not_called()
        assert '未确认' in ask(ws, machines, 'Windows 工作站在线吗？')['text']
        env.rt.router.check_fast_llm_health.side_effect = TimeoutError('SECRET')
        assert '未确认' in ask(ws, machines, '本地模型能用吗？')['text']
        assert '18%' in str(ask(ws, machines, '家里的电脑现在都在做什么？'))
    env.rt.router.check_fast_llm_health.side_effect = None
    with connection(env, kind='pad') as ws:
        assert ask(ws, machines, '家庭计算中心')['card'] is None


def test_voice_and_relock(env, machines):
    with connection(env) as ws:
        events = voice_turn(env, ws, '家里的电脑怎么样了？', member='dad', token=machines)
        assert any(e.get('decision') == 'compute_center' and e.get('card') for e in events)
        def revoke():
            env.rt.revoke_advanced_token(machines)
            return 'CPU 33%'
        nodes._cpu.side_effect = revoke
        reply = ask(ws, machines, '主工作站忙吗？')
        assert reply['card'] is None and '33%' not in reply['text']


@pytest.mark.parametrize('phrase', ['重启家里的电脑', '电脑怎么装系统？', '让 Action-Bridge 开始实验',
                                   '主机忙吗，帮我发消息', '有没有空帮我讲个故事？'])
def test_not_a_computer_read(phrase):
    from server.compute_center import requested
    assert requested(phrase) is None


def test_overview_without_task_access(env, machines, local, monkeypatch):
    from server import app
    choose(env, local)
    monkeypatch.setattr(app, '_can_access_freehand', lambda _: False)
    monkeypatch.setattr(local.fh, 'session_info', lambda *_: pytest.fail('no focus lookup'))
    with connection(env) as ws:
        reply = ask(ws, machines, '家庭计算中心')
        assert '18%' in str(reply) and '关注' not in str(reply)
    nodes._windows_snapshot.assert_not_called()
    nodes._presence.assert_not_called()
