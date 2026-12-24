"""Developer-only P3-C: evaluate the existing P3-B evidence, without a model or code execution."""
import json
import sys

from .developer_delegation import PATCH
from .developer_review import exchange, inbox, match

TASK = '43ea52d02af48f74780b9d9ec9acf0f9'
SESSION = 'ses-c57370d4-0ad4-40b2-8216-efc1fec1fdbc'
AFTER = 'b677fbe994af6600113a8b96bb429dba0ba2ca72f029a6f9693cda1e477f914a'
NEW_TEST = 'server::tests::freehand_source_respects_precedence_and_exact_names'
HOST, WORKER = 'freehand:' + TASK, 'xiaoshu:' + TASK


def decision(status, reason):
    return {'task': TASK, 'session': SESSION, 'in_reply_to': 1019, 'status': status, 'reason': reason}


def accepted_candidate():
    return dict(decision('accepted', 'verified_candidate'), sha256=AFTER, scope='ab-mcp-lib',
                baseline=44, passed=45, regression=NEW_TEST)


def evaluate(facts):
    if (facts['task'] != TASK or facts['session'] != SESSION or facts['patch'] != PATCH
            or facts['file'] != 'crates/mcp/src/server.rs' or facts['sha256'] != AFTER
            or type(facts['exit_code']) is not int):
        return decision('manual_review', 'scope_or_identity_mismatch')
    baseline, agent, independent = (facts[k] for k in ('baseline', 'agent', 'independent'))
    for run in (baseline, agent, independent):
        names, failed = run['names'], run['failures']
        if (not isinstance(names, list) or not isinstance(failed, list)
                or len(set(names)) != len(names) or not set(failed).issubset(names)):
            return decision('manual_review', 'invalid_test_inventory')
    previous = set(baseline['names'])
    expected = previous | {NEW_TEST}
    if len(previous) != 44 or NEW_TEST in previous or baseline['failures']:
        return decision('manual_review', 'unexpected_baseline')
    if set(agent['names']) != expected or set(independent['names']) != expected:
        return decision('manual_review', 'test_inventory_changed')
    if set(agent['failures']) != set(independent['failures']):
        return decision('manual_review', 'conflicting_tests')
    if independent['failures']:
        return decision('rework', 'confirmed_test_failure')
    if facts['exit_code'] != 0:
        return decision('manual_review', 'exit_status_conflicts_with_tests')
    return accepted_candidate()


def handoff_payloads():
    original = {'task': TASK, 'goal': 'implement-freehand-v1', 'proposal_id': 1016, 'patch': PATCH}
    delegation = {'task': TASK, 'request_id': 1017, 'status': 'delegate', 'backend': 'codex',
                  'patch': PATCH, 'scope': 'detached-worktree', 'check': 'ab-mcp-lib'}
    diff = {'task': TASK, 'delegation': 1018, 'session': SESSION, 'status': 'diff_matched', 'sha256': AFTER}
    return original, delegation, diff


def history():
    """Read the exact P3 handoff prefix. A recorded acceptance is not a fresh verdict."""
    requests, replies = inbox(WORKER), inbox(HOST)
    original, delegation, diff = handoff_payloads()
    # No sorting or skipping gaps: each inbox must be the expected ordered prefix.
    chain = ((1017, HOST, WORKER, original, 'requested'),
             (1018, WORKER, HOST, delegation, 'delegated'),
             (1019, HOST, WORKER, diff, 'diff_matched'),
             (1020, WORKER, HOST, accepted_candidate(), 'acceptance_recorded'))
    if (len(requests), len(replies)) not in ((1, 0), (1, 1), (2, 1), (2, 2)):
        raise ValueError('incomplete or ambiguous handoff')
    result = {'messages': []}
    queues = {WORKER: iter(requests), HOST: iter(replies)}
    for mid, sender, recipient, payload, stage in chain[:len(requests) + len(replies)]:
        row = next(queues[recipient])
        if not match(row, mid, sender, recipient, payload):
            raise ValueError('handoff mismatch')
        result['messages'].append(row['id'])
        result['stage'] = stage
    result.update(task=requests[0]['payload']['task'], goal=requests[0]['payload']['goal'])
    if len(requests) == 2:
        result['session'] = requests[1]['payload']['session']
    return result


def execution(snapshot):
    """Interpret a bounded observation, not permission to invoke a worker."""
    prior = history()
    unknown = {'state': 'unknown'}
    if (snapshot['history'] != prior or prior['stage'] == 'requested'
            or snapshot['session'] != SESSION or snapshot['task'] != TASK):
        return unknown
    started, ended, code = (snapshot[k] for k in ('started_at', 'ended_at', 'exit_code'))
    if type(started) is not int or started <= 0:
        return unknown
    if ended is None:
        # A later handoff already asserts the worker finished. Do not regress it.
        if (prior['stage'] == 'delegated' and snapshot['running'] is True
                and code is None and snapshot['liveness'] == 'alive'):
            return {'state': 'running'}
        return unknown
    if (type(ended) is not int or ended < started or type(code) is not int
            or snapshot['running'] is not False or snapshot['liveness'] is not None):
        return unknown
    return {'state': 'succeeded' if code == 0 else 'failed', 'exit_code': code}


def handoff(packet):
    """Advice to the current foreground caller only; never post into the sealed P3 chain."""
    prior = history()
    obs, preview = packet['execution'], packet['preview']
    if packet['history'] != prior or type(packet['verified']) is not bool:
        raise ValueError('changed or invalid history')
    complete = prior['stage'] == 'acceptance_recorded'
    success = obs == {'state': 'succeeded', 'exit_code': 0} and type(obs['exit_code']) is int
    if packet['verified'] and not (complete and success):
        raise ValueError('unbound acceptance')
    if preview not in ('not_requested', 'not_applicable') and not (
            prior['stage'] == 'diff_matched' and success
            and preview in ('rework', 'inconclusive', 'passed_unrecorded')):
        raise ValueError('invalid recovery preview')
    report = {'to': 'freehand', 'task': TASK, 'session': SESSION, 'patch': PATCH,
              'goal': '在隔离工作树增加 Freehand MCP 来源精确识别并保留原测试',
              'scope': 'ab-mcp-lib', 'messages': prior['messages'], 'preview': preview}
    if packet['verified']:
        return dict(report, action='await_human_merge_review', issue='merge_not_authorized')
    if obs == {'state': 'running'} and prior['stage'] == 'delegated':
        return dict(report, action='observe_original_session', issue='worker_active')
    if obs['state'] == 'failed' and type(obs.get('exit_code')) is int and obs['exit_code'] != 0:
        if complete:
            return dict(report, action='reconcile_session_and_receipt', issue='exit_conflicts_with_receipt')
        actions = {'freehand_regression': 'inspect_exact_match_and_precedence',
                   'suite_failures': 'compare_failed_cases_with_baseline',
                   'exit_only': 'inspect_worker_exit_before_editing'}
        hint = obs.get('hint', 'exit_only')
        return dict(report, action=actions[hint], issue=hint, exit_code=obs['exit_code'])
    if not success:
        return dict(report, action='reconcile_original_session', issue='execution_unconfirmed')
    if complete:
        return dict(report, action='compare_current_evidence_with_receipt', issue='verification_inconclusive')
    if prior['stage'] != 'diff_matched':
        return dict(report, action='verify_worktree_and_handoff', issue='missing_diff_receipt')
    if preview == 'rework':
        return dict(report, action='review_confirmed_failures', issue='confirmed_test_failure')
    if preview == 'passed_unrecorded':
        return dict(report, action='request_human_acceptance', issue='missing_final_receipt')
    if preview == 'inconclusive':
        return dict(report, action='inspect_test_and_scope_evidence', issue='verification_inconclusive')
    return dict(report, action='request_readonly_recheck', issue='missing_final_receipt')


def review(facts, record=False):
    requests, replies = inbox(WORKER), inbox(HOST)
    original, delegation, diff = handoff_payloads()
    if (len(requests) != 2 or len(replies) not in (1, 2)
            or not match(requests[0], 1017, HOST, WORKER, original)
            or not match(replies[0], 1018, WORKER, HOST, delegation)
            or not match(requests[1], 1019, HOST, WORKER, diff)):
        return decision('manual_review', 'unverified_handoff')
    verdict = evaluate(facts)
    if len(replies) == 2:
        mid = replies[1]['id']
        if mid <= 1019 or not match(replies[1], mid, WORKER, HOST, verdict):
            return decision('manual_review', 'previous_receipt_conflicts')
        return dict(verdict, receipt=mid, recorded=False)
    if not record or verdict['status'] != 'accepted':
        return verdict
    ack = exchange(7878, '/agent/messages', {'from_session': WORKER, 'to_session': HOST,
                                             'payload': verdict})
    rows = inbox(HOST)
    if (ack.get('status') != 'ok' or type(ack.get('id')) is not int or ack['id'] <= 1019
            or len(rows) != 2 or rows[0] != replies[0] or not match(rows[1], ack['id'], WORKER, HOST, verdict)):
        return decision('manual_review', 'receipt_unconfirmed')
    return dict(verdict, receipt=ack['id'], recorded=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--history']:
        print(json.dumps(history()))
    elif sys.argv[1:] == ['--handoff']:
        print(json.dumps(handoff(json.loads(sys.stdin.read(2048)))))
    elif sys.argv[1:] == ['--execution']:
        print(json.dumps(execution(json.loads(sys.stdin.read(2048)))))
    elif sys.argv[1:] in ([], ['--record']):
        print(json.dumps(review(json.loads(sys.stdin.read(32768)), record=bool(sys.argv[1:]))))
    else:
        sys.exit('usage: developer_acceptance [--record | --history | --execution | --handoff]')
