import unittest
from unittest.mock import patch
from server import developer_acceptance as a


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        names = [f'test_{i}' for i in range(44)]
        self.facts = {'task': a.TASK, 'session': a.SESSION, 'file': 'crates/mcp/src/server.rs',
                      'patch': a.PATCH, 'sha256': a.AFTER, 'exit_code': 0,
                      'baseline': {'names': names, 'failures': []},
                      'agent': {'names': names + [a.NEW_TEST], 'failures': []},
                      'independent': {'names': names + [a.NEW_TEST], 'failures': []}}
        self.requests = [self.row(1017, {'task': a.TASK, 'goal': 'implement-freehand-v1',
                                         'proposal_id': 1016, 'patch': a.PATCH}),
                         self.row(1019, {'task': a.TASK, 'delegation': 1018, 'session': a.SESSION,
                                         'status': 'diff_matched', 'sha256': a.AFTER})]
        self.replies = [self.row(1018, {'task': a.TASK, 'request_id': 1017, 'status': 'delegate',
                                        'backend': 'codex', 'patch': a.PATCH,
                                        'scope': 'detached-worktree', 'check': 'ab-mcp-lib'}, reply=True)]

    def row(self, mid, payload, reply=False):
        sender, recipient = (a.WORKER, a.HOST) if reply else (a.HOST, a.WORKER)
        return {'id': mid, 'from_session': sender, 'to_session': recipient, 'payload': payload}

    def test_agreement_and_readonly_preview(self):
        with patch.object(a, 'inbox', side_effect=[self.requests, self.replies]), patch.object(a, 'exchange') as post:
            result = a.review(self.facts)
            self.assertEqual((result['status'], result['passed']), ('accepted', 45))
            post.assert_not_called()

    def test_matching_failures_require_rework_but_no_automatic_action(self):
        for run in ('agent', 'independent'):
            self.facts[run]['failures'] = [a.NEW_TEST]
        self.facts['exit_code'] = 1
        with patch.object(a, 'inbox', side_effect=[self.requests, self.replies]), patch.object(a, 'exchange') as post:
            self.assertEqual(a.review(self.facts, record=True)['status'], 'rework')
            post.assert_not_called()

    def test_conflict_or_same_count_different_inventory(self):
        for changed in ({'failures': [a.NEW_TEST]}, {'names': ['substitute'] + self.facts['agent']['names'][1:]},
                        {'names': self.facts['agent']['names'][:-1] + ['test_0']}):
            with patch.dict(self.facts['agent'], changed):
                self.assertEqual(a.evaluate(self.facts)['status'], 'manual_review')

    def test_fails_closed_on_stale_identity_or_scope(self):
        for key in ('task', 'session', 'sha256', 'file', 'patch', 'exit_code'):
            self.assertEqual(a.evaluate({**self.facts, key: 'wrong'})['status'], 'manual_review')

    def test_no_replay_on_wrong_or_duplicate_handoff(self):
        for requests in ([], self.requests * 2, [self.requests[0], {**self.requests[1], 'id': 1020}]):
            with patch.object(a, 'inbox', side_effect=[requests, self.replies]), patch.object(a, 'exchange') as post:
                self.assertEqual(a.review(self.facts, record=True)['status'], 'manual_review')
                post.assert_not_called()

    def test_post_readback_and_repeat(self):
        posted = self.replies + [self.row(1020, a.evaluate(self.facts), reply=True)]
        with patch.object(a, 'inbox', side_effect=[self.requests, self.replies, posted, self.requests, posted]), \
             patch.object(a, 'exchange', return_value={'status': 'ok', 'id': 1020}) as post:
            first = a.review(self.facts, record=True)
            second = a.review(self.facts, record=True)
            self.assertTrue(first['recorded'])
            self.assertFalse(second['recorded'])
            self.assertEqual(first['receipt'], second['receipt'])
            post.assert_called_once()

    def test_wrong_readback_cannot_pass(self):
        with patch.object(a, 'inbox', side_effect=[self.requests, self.replies, self.replies]), \
             patch.object(a, 'exchange', return_value={'status': 'ok', 'id': 1020}):
            self.assertEqual(a.review(self.facts, record=True)['status'], 'manual_review')

    def test_history_recovers_only_the_persisted_prefix_without_posting(self):
        replies = self.replies + [self.row(1020, a.evaluate(self.facts), reply=True)]
        stages = ['requested', 'delegated', 'diff_matched', 'acceptance_recorded']
        for n, stage in enumerate(stages, 1):
            with self.subTest(stage=stage), patch.object(a, 'exchange') as send, \
                 patch.object(a, 'inbox', side_effect=[self.requests[:(n+1)//2], replies[:n//2]]):
                state = a.history()
                self.assertEqual(state['messages'], list(range(1017, 1017 + n)))
                self.assertEqual(state['stage'], stage)
                self.assertEqual(state.get('session'), a.SESSION if n >= 3 else None)
                send.assert_not_called()

    def test_history_rejects_gaps_duplicates_and_unrelated_receipts(self):
        receipt = self.row(1020, a.evaluate(self.facts), reply=True)
        invalid = [([], []), (self.requests, []), (self.requests[::-1], self.replies),
                   (self.requests, self.replies * 2), (self.requests, self.replies + [receipt] * 2)]
        for change in ({'id': 1021}, {'from_session': 'other'}, {'to_session': 'other'},
                       {'payload': {**receipt['payload'], 'sha256': 'stale'}},
                       {'payload': {**receipt['payload'], 'session': 'unrelated'}}):
            invalid.append((self.requests, self.replies + [{**receipt, **change}]))
        for requests, replies in invalid:
            with patch.object(a, 'inbox', side_effect=[requests, replies]), self.assertRaises(ValueError):
                a.history()

    def test_execution_requires_positive_liveness_before_handoff(self):
        prior = {'task': a.TASK, 'stage': 'delegated', 'messages': [1017, 1018]}
        snapshot = {'history': prior, 'session': a.SESSION, 'task': a.TASK, 'started_at': 1,
                    'ended_at': None, 'exit_code': None, 'running': True, 'liveness': 'alive'}
        with patch.object(a, 'history', return_value=prior):
            self.assertEqual(a.execution(snapshot), {'state': 'running'})
            for change in ({'liveness': 'dead'}, {'liveness': 'untracked'}, {'liveness': None},
                           {'running': False}, {'exit_code': 0}, {'history': {}}, {'started_at': True},
                           {'session': 'other'}, {'task': 'other'}):
                self.assertEqual(a.execution({**snapshot, **change}), {'state': 'unknown'})
            for stage in ('requested', 'diff_matched', 'acceptance_recorded'):
                with patch.dict(prior, stage=stage):
                    self.assertEqual(a.execution(snapshot), {'state': 'unknown'})

    def test_execution_exit_never_implies_engineering_acceptance(self):
        prior = {'task': a.TASK, 'stage': 'delegated', 'messages': [1017, 1018]}
        snapshot = {'history': prior, 'session': a.SESSION, 'task': a.TASK, 'started_at': 2,
                    'ended_at': 3, 'exit_code': 0, 'running': False, 'liveness': None}
        with patch.object(a, 'history', return_value=prior):
            self.assertEqual(a.execution(snapshot), {'state': 'succeeded', 'exit_code': 0})
            for code in (-9, 1, 127):
                self.assertEqual(a.execution({**snapshot, 'exit_code': code}), {'state': 'failed', 'exit_code': code})
            for change in ({'ended_at': 1}, {'ended_at': True}, {'exit_code': None}, {'exit_code': False},
                           {'running': True}, {'liveness': 'alive'}):
                self.assertEqual(a.execution({**snapshot, **change}), {'state': 'unknown'})


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.prior = {'stage': 'delegated', 'task': a.TASK, 'goal': 'implement-freehand-v1',
                      'messages': [1017, 1018]}
        self.obs = {'state': 'failed', 'exit_code': 1}
        self.packet = {'history': self.prior, 'execution': self.obs, 'preview': 'not_requested', 'verified': False}
        self.enterContext(patch.object(a, 'history', return_value=self.prior))
        self.post = self.enterContext(patch.object(a, 'exchange'))

    def tearDown(self):
        self.post.assert_not_called()

    def test_failure_hints_do_not_leak_or_prescribe_automatic_retries(self):
        for hint, action in [('exit_only', 'inspect_worker_exit_before_editing'),
                             ('freehand_regression', 'inspect_exact_match_and_precedence'),
                             ('suite_failures', 'compare_failed_cases_with_baseline')]:
            with patch.dict(self.obs, hint=hint, stderr='sensitive'):
                report = a.handoff(self.packet)
                self.assertEqual((report['action'], report['exit_code']), (action, 1))
                self.assertNotIn('sensitive', str(report))
                self.assertEqual(report['messages'], [1017, 1018])

    def test_live_unknown_and_failed_after_acceptance_do_not_reopen(self):
        for status, action in [('unknown', 'reconcile_original_session'), ('running', 'observe_original_session')]:
            with patch.dict(self.packet, execution={'state': status}):
                self.assertEqual(a.handoff(self.packet)['action'], action)
        self.prior.update(stage='acceptance_recorded', session=a.SESSION, messages=[1017, 1018, 1019, 1020])
        self.assertEqual(a.handoff(self.packet)['issue'], 'exit_conflicts_with_receipt')

    def test_preview_requires_matching_history_and_is_not_receipt(self):
        self.packet['preview'] = 'passed_unrecorded'
        with self.assertRaises(ValueError):
            a.handoff(self.packet)
        self.prior.update(stage='diff_matched', session=a.SESSION, messages=[1017, 1018, 1019])
        self.obs.update(state='succeeded', exit_code=0)
        for preview, action in [('not_requested', 'request_readonly_recheck'),
                                ('passed_unrecorded', 'request_human_acceptance'),
                                ('rework', 'review_confirmed_failures'),
                                ('inconclusive', 'inspect_test_and_scope_evidence')]:
            self.assertEqual(a.handoff(dict(self.packet, preview=preview))['action'], action)
        for change in ({'verified': True}, {'history': {}}, {'preview': 'accepted'}):
            with self.assertRaises(ValueError):
                a.handoff({**self.packet, **change})

    def test_historical_acceptance_alone_never_authorizes_merge(self):
        self.prior.update(stage='acceptance_recorded', session=a.SESSION, messages=[1017, 1018, 1019, 1020])
        self.obs.update(state='succeeded', exit_code=0)
        self.assertEqual(a.handoff(self.packet)['issue'], 'verification_inconclusive')
        self.assertEqual(a.handoff(dict(self.packet, verified=True))['issue'], 'merge_not_authorized')
