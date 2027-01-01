"""B41: independent synthetic exports only. No bridge, model or runner is invoked."""
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from server import task_focus as focus
from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn, voice_turn  # noqa: F401
from tests.test_home_operations import local  # noqa: F401
from tests.test_task_continuity import choose, focus_reply


@pytest.mark.parametrize('phrase', ['小舒，我关注的任务测试通过了吗？', '刚才那项任务验收了吗？',
                                     '之前那个任务有结果了吗？', '我关注的任务执行完了吗？'])
def test_result_intent(phrase):
    assert focus.is_followup(phrase)
    assert not focus.is_followup('帮我执行测试并发布')


def test_no_receipt_is_not_a_failure(env, local):
    choose(env, local)
    token = admin(env)[0]
    with connection(env) as ws:
        first = focus_reply(text_turn(ws, '我关注的任务测试通过了吗？', advanced_token=token))
        assert '没有可核对的测试结果' in first['text']
        second = focus_reply(voice_turn(env, ws, '那验收了吗？', member='dad', token=token))
        assert '没有本人验收记录' in second['text']
        assert '演示' not in str(second)
    assert not env.calls


def ab(**patch):
    return dict(outcome_id='out-demo', contract_id='task-demo', revision=2, status='achieved',
                provenance='agent_reported', verification='unknown', verification_method='none',
                evidence_digest_count=0, user_acceptance='unknown', acceptance_provenance='unavailable',
                rollback_status='not_needed', counts={}) | patch


def action(state='finished', passed=True):
    completed = state == 'finished'
    receipt = dict(version=1, run_id='run-demo', state=state, adapter='devlab-form',
                   execution=dict(completed=completed, dispatched=True if completed else None,
                                  receipt_valid=completed and passed is not None),
                   verification=dict(passed=passed, replay_matches=True))
    return dict(run_id='run-demo', state=state, passed=passed, spec=dict(scenario_id='devlab-form'),
                summary=dict(verdict={True:'passed', False:'failed', None:'undetermined'}[passed],
                             text='SECRET 已经发布'), receipt=receipt)


def sample(outcome=None, report=None):
    from server.task_results import Sample
    return Sample('demo', 100, 'task-demo', 2, 'out-demo', 'run-demo', outcome, report)


def render(data, question='做完了吗？'):
    info = dict(id='demo', updated=100, activity='idle')
    refs = focus.TaskFocus()
    refs.set('parent', info, sample=data)
    text, card = focus.answer(question, refs.get('parent'), info, None)
    assert '演示' in text and '演示' in card['title']
    assert all(v not in str((text, card)) for v in ('SECRET', 'task-demo', 'run-demo', 'out-demo'))
    return text, ' '.join(card['points'])


def test_claim_is_not_a_test_or_acceptance():
    text, points = render(sample(ab(verification='verified', verification_method='tests', evidence_digest_count=1)))
    assert '执行方报告' in text and '测试通过' not in points and '本人已验收' not in points


def test_independent_tests_do_not_mean_owner_acceptance():
    outcome = ab(provenance='harness_verified', verification='verified', verification_method='tests',
                 evidence_digest_count=1)
    text, points = render(sample(outcome), '测试通过了吗？')
    assert '测试通过' in text and '没有本人验收记录' in points
    text, _ = render(sample(outcome | {'verification_method':'postcondition'}), '测试通过了吗？')
    assert '没有可核对的测试结果' in text


def test_owner_and_rollback_are_separate():
    outcome = ab(provenance='owner_attested', user_acceptance='accepted', acceptance_provenance='owner_explicit',
                 verification='verified', verification_method='owner_confirmation', evidence_digest_count=1)
    assert '本人已验收' in render(sample(outcome), '验收了吗？')[0]
    for patch in (dict(rollback_status='completed'), dict(rollback_status='failed'), dict(status='blocked'),
                  dict(provenance='agent_reported'), dict(acceptance_provenance='unavailable')):
        assert '本人已验收' not in str(render(sample(outcome | patch)))
    assert '未接受' in render(sample(outcome | {'user_acceptance':'rejected'}), '验收了吗？')[0]


@pytest.mark.parametrize('state,label', [('queued','排队'), ('intent','等待执行回执'), ('running','执行中'),
                                         ('stopping','停止中'), ('failed','执行失败'), ('cancelled','已取消'),
                                         ('unknown','执行状态未确认'), ('finished','执行结束')])
def test_no_action_verdict(state, label):
    text, points = render(sample(report=action(state,None)), '执行完了吗？')
    assert label in text and '目标通过' not in points


def test_finished_and_reproducible_can_still_fail():
    text, points = render(sample(ab(), action(passed=False)))
    assert '目标未通过' in text and '执行结束' in points and '本人已验收' not in points
    text, points = render(sample(report=action()), '有结果了吗？')
    assert '实验目标通过' in text and '没有本人验收记录' in points and '测试通过' not in points


@pytest.mark.parametrize('change', ['sid','updated','revision','contract_id','outcome_id','run_id',
                                    'receipt_id','passed','state','missing','replay_only','valid','dispatched'])
def test_inconsistent_or_wrong_scope_never_promotes(change):
    report = action()
    data = sample(ab(),report)
    if change in ('sid','updated','revision','contract_id','outcome_id','run_id'):
        data = replace(data, **{change: 'different'})
    elif change == 'receipt_id':
        report['receipt']['run_id'] = 'other'
    elif change == 'passed':
        report['passed'] = 1
    elif change == 'state':
        report['state'] = 'running'
    elif change == 'missing':
        del report['receipt']['verification']['passed']
    elif change == 'replay_only':
        report['summary']['verdict'] = 'failed'
    elif change == 'valid':
        report['receipt']['execution']['receipt_valid'] = False
    else:
        report['receipt']['execution']['dispatched'] = False
    assert '无法核对' in render(data)[0]


def test_phone_result_reselect_and_no_dispatch(env, local, monkeypatch):
    send = AsyncMock()
    monkeypatch.setattr(local.fh, 'send', send)
    info = local.fh.session_info(local.sid)
    local.fh.focus.set('dad', info, sample=replace(sample(ab(), action(passed=False)),
                                                 sid=local.sid, updated=info['updated']))
    token = admin(env)[0]
    with connection(env) as ws:
        first = focus_reply(text_turn(ws, '我关注的任务有结果了吗？', advanced_token=token))
        assert '演示' in first['text'] and '目标未通过' in first['text']
        assert first['card']['kind'] == 'task_focus' and local.sid not in str(first)
        assert '执行结束' in focus_reply(text_turn(ws, '执行完了吗？', advanced_token=token))['text']
        choose(env, local)
        assert '演示' not in str(focus_reply(text_turn(ws, '我关注的任务怎么样了？', advanced_token=token)))
    assert not env.calls and not env.store.list_turns(member_id='dad')
    env.external.assert_not_awaited()
    send.assert_not_awaited()


def test_mixed_evidence_and_no_deployment():
    checked = ab(provenance='harness_verified', verification='verified', verification_method='tests',
                 evidence_digest_count=1)
    assert '独立测试通过' in render(sample(checked))[0]
    assert '没有正式部署回执' in render(sample(checked), '上线了吗？')[0]
    text, points = render(sample(checked, action(passed=False)), '测试通过了吗？')
    assert '独立测试通过' in text and '实验目标未通过' in text
    assert '没有本人验收记录' in points
    assert '部分完成' in render(sample(ab(status='partially_achieved')))[0]
    assert '阻碍' in render(sample(ab(status='blocked')))[0]


def test_a_passed_scenario_does_not_finish_a_partial_contract():
    text, points = render(sample(ab(status='partially_achieved'), action()))
    assert '部分完成' in text and '实验目标通过' in text and '本人已验收' not in points


def test_browser_cannot_inject_export(env, local):
    from tests.test_task_continuity import FOCUS
    res = env.client.post(FOCUS, headers=local.headers, json={'sid': local.sid, 'sample': ab()})
    assert res.status_code == 400
    assert local.fh.focus.get('dad') is None
