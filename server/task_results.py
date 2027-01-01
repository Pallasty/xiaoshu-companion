"""B41: explain synthetic exports, never fetch a run or establish authority."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    # Explicit correlation supplied by the offline fixture, never inferred from labels or times.
    sid: str
    updated: int
    contract_id: str
    revision: int
    outcome_id: str
    run_id: str
    outcome: dict | None = None  # AgentTaskOutcomeSummary
    report: dict | None = None   # Action compact report with receipt v1


@dataclass(frozen=True)
class Facts:
    claim: str = '未收到结果声明'
    check: str = '没有可核对的测试结果'
    owner: str = '没有本人验收记录'
    caution: str = ''
    incomplete: bool = False


_CLAIMS = {'achieved': '报告已完成', 'partially_achieved': '报告部分完成',
           'blocked': '报告遇到阻碍', 'abandoned': '报告已放弃'}
_ACCEPT = {'accepted': 'owner_explicit', 'rejected': 'owner_explicit',
           'corrected': 'owner_correction', 'unknown': 'unavailable'}
_STATES = {'queued': '排队中', 'running': '执行中', 'intent': '等待执行回执', 'stopping': '停止中',
           'finished': '执行结束', 'failed': '执行失败', 'cancelled': '已取消', 'unknown': '执行状态未确认'}


def _outcome(sample: Sample) -> Facts:
    row = sample.outcome
    if row is None:
        return Facts()
    method, verification = row['verification_method'], row['verification']
    count, source = row['evidence_digest_count'], row['provenance']
    status, acceptance = row['status'], row['user_acceptance']
    rollback = row['rollback_status']
    if (not sample.contract_id or not sample.outcome_id or row['contract_id'] != sample.contract_id
            or row['outcome_id'] != sample.outcome_id or type(row['revision']) is not int
            or type(sample.revision) is not int or row['revision'] != sample.revision or sample.revision < 1
            or source not in ('harness_verified', 'owner_attested', 'agent_reported')
            or method not in ('tests', 'postcondition', 'owner_confirmation', 'mixed', 'none')
            or verification not in ('verified', 'not_verified', 'unknown')
            or rollback not in ('not_needed', 'available', 'completed', 'failed', 'unknown')
            or type(count) is not int or count < 0 or (method == 'none' and count)
            or (verification == 'verified' and (not count or method == 'none'))
            or (source == 'harness_verified' and verification != 'verified')
            or (status in ('achieved', 'partially_achieved') and verification == 'not_verified')
            or _ACCEPT[acceptance] != row['acceptance_provenance']):
        raise ValueError('inconsistent outcome')
    claim = ('执行方' if source == 'agent_reported' else '任务记录') + _CLAIMS[status]
    check, owner = Facts.check, Facts.owner
    caution = ''
    if source == 'harness_verified' and status == 'achieved':
        if method == 'tests':
            check = '独立测试通过'
        elif method in ('postcondition', 'mixed'):
            check = '没有可核对的测试结果，只有独立核验记录'
    if source == 'owner_attested':
        if acceptance == 'accepted' and status == 'achieved' and verification == 'verified':
            owner = '本人已验收'
        elif acceptance in ('rejected', 'corrected'):
            caution = owner = '本人未接受' if acceptance == 'rejected' else '本人已提出更正'
    if rollback in ('completed', 'failed'):
        caution = '结果已经回退' if rollback == 'completed' else '回退失败，当前结果未确认'
    return Facts(claim, check, owner, caution, status != 'achieved')


def _action(sample: Sample) -> tuple[str, str, bool | None]:
    report = sample.report
    if report is None:
        return '没有实验执行回执', '', None
    receipt = report['receipt']
    execution = receipt['execution']
    state, verdict = report['state'], report['passed']
    finished = state == 'finished'
    valid = finished and type(verdict) is bool
    if (not sample.run_id or report['run_id'] != sample.run_id or receipt['run_id'] != sample.run_id
            or type(receipt['version']) is not int or receipt['version'] != 1 or receipt['state'] != state
            or report['spec']['scenario_id'] != receipt['adapter']
            or receipt['adapter'] not in ('synthetic-1d', 'devlab-form', 'playlab-door', 'simlab-two-barriers')
            or execution['completed'] is not finished or execution['receipt_valid'] is not valid
            or (finished and execution['dispatched'] is not True)
            or (verdict is not None and not valid) or receipt['verification']['passed'] is not verdict
            or report['summary']['verdict'] != {True:'passed', False:'failed', None:'undetermined'}[verdict]):
        raise ValueError('inconsistent action receipt')
    label = {True:'实验目标通过', False:'实验目标未通过', None:'实验目标未判定'}[verdict]
    return _STATES[state], label, verdict


def explain(sample: Sample, sid: str, updated: int, question: str) -> tuple[str, list[str]]:
    """Only closed labels leave this boundary. Never echo tool text, IDs or private evidence."""
    try:
        if (not sid or sid != sample.sid or type(sample.updated) is not int or sample.updated != updated
                or (sample.outcome is None and sample.report is None)):
            raise ValueError('unbound')
        facts = _outcome(sample)
        execution, target, passed = _action(sample)
    except (KeyError, TypeError, ValueError, IndexError):
        return '演示：结果无法核对，请先确认对应的任务和回执。', ['结果无法核对']

    owner, caution = facts.owner, facts.caution
    if sample.report and passed is not True:
        if owner == '本人已验收':
            caution = caution or '验收记录和实验结果需要复核'
        if passed is False or execution in ('已取消', '执行失败'):
            caution = caution or (target if passed is False else execution)
    if caution and owner == '本人已验收':
        owner = '当前验收未确认'
    if owner == '本人已验收':
        result = owner
    elif facts.incomplete:
        result = facts.claim + (f'，{target}' if target else '')
    elif target:
        result = f'{execution}，{target}'
    elif facts.check == '独立测试通过':
        result = facts.check
    else:
        result = facts.claim
    if caution and caution not in result:
        result = caution
    if question == 'execution':
        result = execution
    elif question == 'acceptance':
        result = owner
    elif question == 'tests':
        result = facts.check
    elif question == 'deployment':
        result = '没有正式部署回执'
    details = [facts.claim, facts.check, owner]
    if target:
        details.insert(0, f'{execution} · {target}')
    if caution and caution not in details and caution not in (target, execution):
        details.insert(0, caution)
    if caution and caution not in result:
        result += '。' + caution
    elif owner != '本人已验收' and not caution and question == 'result':
        result += '。' + owner
    return '演示：' + result + '。', details
