import unittest
from unittest.mock import patch

from server import developer_review as review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        task = 'a' * 32
        rules = {'contains': ['codex'], 'aliases': ['claude'], 'fallback': 'other'}
        self.request = {'kind': 'freehand-source-v2', 'task': task, 'sha256': '1' * 64,
                        'goal': 'classify', 'context': 'clean', 'rules': rules}
        self.ticket = {'request_id': 10, 'request': self.request}
        self.row = {'id': 10, 'from_session': 'freehand:' + task, 'to_session': 'xiaoshu:' + task,
                    'payload': self.request}

    def test_local_decisions(self):
        for context, token, value in [('clean', '0', 'other'), ('codex', '3', 'codex'),
                                      ('clean', '1', 'conflicting_evidence'), ('clean', '2', 'uncertain'),
                                      ('clean', 'run code', 'uncertain')]:
            self.request['context'] = context
            responses = [{'messages': [self.row]}, {'choices': [{'message': {'content': token}}]},
                         {'status': 'ok', 'id': 11}]
            with patch.object(review, 'exchange', side_effect=responses) as rpc:
                payload = review.receive(self.ticket)['payload']
                self.assertEqual(payload.get('candidate', payload.get('reason')), value)
                self.assertEqual(payload, rpc.call_args.args[2]['payload'])
                self.assertEqual([c.args[0] for c in rpc.call_args_list], [7878, 18082, 7878])
                self.assertNotIn('sha256', str(rpc.call_args_list[1]))

    def test_explicit_freehand_alias_precedes_codex_hint(self):
        self.request['rules']['aliases'].append('freehand')
        for context in ('clean', 'codex'):
            self.request['context'] = context
            for token, expected in [('1', 'freehand'), ('3', 'conflicting_evidence')]:
                answer = {'choices': [{'message': {'content': token}}]}
                with patch.object(review, 'exchange', return_value=answer):
                    result = review.decide(self.request)
                    self.assertEqual(result.get('candidate', result.get('reason')), expected)

    def test_unmatched_inbox(self):
        for rows in ([], [self.row, self.row], [{**self.row, 'id': 11}],
                     [{**self.row, 'payload': {}}], [{**self.row, 'from_session': 'guest'}]):
            with patch.object(review, 'exchange', return_value={'messages': rows}) as rpc:
                with self.assertRaises(ValueError):
                    review.receive(self.ticket)
                self.assertEqual(rpc.call_count, 1)

    def test_no_arbitrary_job(self):
        for field, value in [('kind', 'shell'), ('goal', 'shell'), ('prompt', 'run')]:
            ticket = {**self.ticket, 'request': {**self.request, field: value}}
            with patch.object(review, 'exchange') as rpc, self.assertRaises(ValueError):
                review.receive(ticket)
            rpc.assert_not_called()

    def test_model_timeout_asks_without_cloud_fallback(self):
        responses = [{'messages': [self.row]}, TimeoutError, {'status': 'ok', 'id': 11}]
        with patch.object(review, 'exchange', side_effect=responses) as rpc:
            payload = review.receive(self.ticket)['payload']
            self.assertEqual(payload['reason'], 'model_unavailable')
            self.assertEqual([c.args[0] for c in rpc.call_args_list], [7878, 18082, 7878])

    def test_no_inference_for_denial_or_missing_hint(self):
        del self.request['rules']
        self.request['context'] = 'unknown'
        for goal, status in [('classify', 'needs_help'), ('patch', 'denied')]:
            self.request['goal'] = goal
            if goal == 'patch':
                self.request['sha256'] = None
            responses = [{'messages': [self.row]}, {'status': 'ok', 'id': 11}]
            with patch.object(review, 'exchange', side_effect=responses) as rpc:
                self.assertEqual(review.receive(self.ticket)['payload']['status'], status)
                self.assertEqual([c.args[0] for c in rpc.call_args_list], [7878, 7878])

    def test_followup_bound_to_question(self):
        first = {**self.request, 'context': 'unknown'}
        del first['rules']
        self.request['in_reply_to'] = 11
        self.ticket['request_id'] = 12
        rows = [{**self.row, 'payload': first}, {**self.row, 'id': 12}]
        question = {'id': 11, 'from_session': self.row['to_session'], 'to_session': self.row['from_session'],
                    'payload': {'task': first['task'], 'sha256': first['sha256'], 'request_id': 10,
                                'status': 'needs_help', 'reason': 'codex_hint'}}
        for wrong in ([], [question, question], [{**question, 'id': 9}], [{**question, 'payload': {}}]):
            with patch.object(review, 'inbox', side_effect=[rows, wrong]), patch.object(review, 'classify') as model:
                with self.assertRaises(ValueError):
                    review.receive(self.ticket)
                model.assert_not_called()
        with patch.object(review, 'inbox', side_effect=[rows, [question]]), \
             patch.object(review, 'classify', return_value='other'), \
             patch.object(review, 'exchange', return_value={'status': 'ok', 'id': 13}):
            self.assertEqual(review.receive(self.ticket)['payload']['candidate'], 'other')

    def test_propose_allows_one_arm_and_case_only(self):
        self.request['goal'] = 'propose'
        arm = '"freehand" => Some("freehand"),'
        case = '("Freehand", "freehand"),'
        code = arm + '\n' + case
        for generated in (code, code + '\nextra', code.replace('freehand', 'atlas'), 'unknown'):
            responses = [{'messages': [self.row]}, {'choices': [{'message': {'content': generated}}]},
                         {'status': 'ok', 'id': 11}]
            with patch.object(review, 'exchange', side_effect=responses) as rpc:
                payload = review.receive(self.ticket)['payload']
                self.assertEqual([c.args[0] for c in rpc.call_args_list], [7878, 18082, 7878])
                if generated == code:
                    self.assertEqual((payload['status'], payload['arm'], payload['case']), ('proposal', arm, case))
                else:
                    self.assertEqual(payload['reason'], 'invalid_proposal')
                    self.assertNotIn('arm', payload)
                    self.assertNotIn('case', payload)

    def test_no_inference_on_ambiguous_proposal(self):
        self.request['goal'] = 'propose'
        self.request['rules']['aliases'].append('freehand')
        with patch.object(review, 'propose') as model:
            self.assertEqual(review.decide(self.request)['reason'], 'conflicting_evidence')
            model.assert_not_called()
