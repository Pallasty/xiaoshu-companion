"""Synthetic daily status turns: evidence is the answer, not just a model hint."""

from unittest.mock import AsyncMock

import pytest

from server import app as api
from tests.test_daily_readonly_role_workflows import connection, env, text_turn, voice_turn  # noqa: F401
from tests.test_phase1_workflow_boundaries import configure, replies


def snapshot(events):
    answers = [e for e in events if e['type'] == 'assistant_text']
    assert len(answers) == 1
    answer = answers[0]
    assert (answer['route'], answer['phase'], answer.get('decision')) == ('local', 'direct', 'status_snapshot')
    return answer['text']


@pytest.mark.parametrize('mode', ['offline', 'hybrid'])
def test_two_explicit_checks_once_each_without_generation(env, monkeypatch, mode):
    monkeypatch.setattr(env.rt.controls, 'cloud_mode', mode)
    env.inventory.return_value = {'adapters': {
        'onkyo': {'reachable': True, 'tcp_responding': False, 'model': 'private-model'},
        'home_assistant': {'configured': True, 'reachable': True, 'entities_count': 8},
        'mqtt': {'configured': True, 'detail': 'private-broker'},
    }}
    personal = AsyncMock(return_value=None)
    monkeypatch.setattr(api, "personal_answer", personal)
    budget = env.rt.meter.cloud_calls_used
    with connection(env) as ws:
        result = snapshot(text_turn(ws, '请检查一下你的状态和家里的设备。'))
    assert all(w in result for w in ('本地模型正常', '家庭记忆就绪', '安桥功放', '未确认', '8 个实体', '手机'))
    assert '8 台' not in result and 'private' not in result and 'test1234' not in result
    assert not env.calls and env.rt.meter.cloud_calls_used == budget
    personal.assert_not_awaited()
    env.inventory.assert_awaited_once()
    env.control.assert_not_awaited()
    env.external.assert_not_awaited()
    env.search.assert_not_awaited()
    ops = env.store.list_agent_ops()
    assert sorted(o['tool_name'] for o in ops) == ['assistant_status', 'home_status']
    assert all(not o['args_summary'] and not o['result_summary'] for o in ops)
    log = env.store.list_routing_logs()[0]
    assert log['resolved_backend'] == 'status_snapshot' and log['deep_elapsed_ms'] == 0


@pytest.mark.parametrize('error', [TimeoutError(), ValueError('private error')])
def test_partial_read_failure_does_not_invent_or_retry(env, error):
    env.inventory.side_effect = error
    with connection(env) as ws:
        result = snapshot(text_turn(ws, '家里有哪些设备，另外你现在正常吗？'))
    assert '无法确认' in result and '本地模型正常' in result
    assert 'private' not in result and '功放' not in result
    env.inventory.assert_awaited_once()
    assert not env.calls
    assert sorted(o['status'] for o in env.store.list_agent_ops()) == ['error', 'ok']


def test_restricted_voice_retains_no_text_and_no_personal_context(env):
    with connection(env) as ws:
        result = snapshot(voice_turn(env, ws, '现在家中有哪些设备？'))
    assert '安桥功放' in result and '手机' in result
    assert not env.calls and not env.store.list_turns(member_id='dad')
    env.rt.ab.search_family_memories.assert_not_awaited()
    event = api.turn_diagnostics.list_events(env.store)[0]
    assert event['decision'] == 'status_snapshot' and event['restricted']
    assert not {'user_text', 'assistant_text'}.intersection(event)


def test_role_denied_is_not_an_invitation_to_guess(env):
    configure(env, tools=['assistant_status'])
    with connection(env) as ws:
        result = snapshot(text_turn(ws, '你的状态和家里的设备状态怎么样？'))
    assert '本地模型正常' in result and '未开放' in result
    env.inventory.assert_not_awaited()
    assert not env.calls


def test_revocation_during_read_suppresses_result(env):
    async def revoke(**kwargs):
        from server import role_workflows
        env.store.set_setting(role_workflows.SETTING_KEY, '{"parent":{"workflow":"conversation"}}')
        return {'adapters': {'onkyo': {'reachable': True}}}
    env.inventory.side_effect = revoke
    with connection(env) as ws:
        result = snapshot(text_turn(ws, '查看家里的设备状态'))
    assert '未开放' in result and '功放' not in result and '手机' not in result


def test_specific_diagnosis_still_uses_existing_evidence_path(env):
    with connection(env) as ws:
        events = text_turn(ws, '为什么家里的设备经常掉线？')
    assert '已读取本地状态' in replies(events)
    assert len(env.calls) == 1 and not env.calls[0]['enable_tools']
    env.inventory.assert_awaited_once()


@pytest.mark.parametrize('request_text', [
    '打开家里的设备', '先查家里设备状态再打开电视', '为什么家里设备不在线',
    '检查一下家里的设备和我的记忆', '给我推荐家里的设备', '厨房的电视开着吗',
])
def test_unrelated_or_mixed_requests_do_not_match(request_text):
    from server.status_snapshot import requested_status
    assert not requested_status(request_text)


def test_partial_unknown_state_and_duplicate_requests(env, monkeypatch):
    monkeypatch.setattr(env.rt.router, 'check_fast_llm_health', AsyncMock(return_value=False))
    with connection(env) as ws:
        result = snapshot(text_turn(ws, '你的状态和你现在的状态'))
    assert '本地模型暂不可用' in result and '家庭记忆就绪' in result
    assert len(env.store.list_agent_ops()) == 1
    assert not env.calls
    env.inventory.assert_not_awaited()


async def _delayed_gateway(**kwargs):
    import asyncio
    await asyncio.sleep(.01)
    return {'adapters': {'onkyo': {'reachable': False}}}


def test_host_status_time_is_not_model_latency(env):
    env.inventory.side_effect = _delayed_gateway
    before = list(env.rt.meter.fast_llm_samples_ms)
    with connection(env) as ws:
        events = text_turn(ws, '看看家里有哪些设备')
    assert '暂不可达' in snapshot(events)
    answer = next(e for e in events if e['type'] == 'assistant_text')
    assert answer['elapsed_ms'] > 0 and answer['target_tier'] == 'status_snapshot'
    assert list(env.rt.meter.fast_llm_samples_ms) == before
    assert env.store.list_turns(member_id='dad')[0]['llm_ms'] == 0
    log = env.store.list_routing_logs()[0]
    assert log['proposed_tier'] == 'status_snapshot' and log['fast_elapsed_ms'] == 0
    assert env.store.list_agent_ops()[0]['elapsed_ms'] > 0
