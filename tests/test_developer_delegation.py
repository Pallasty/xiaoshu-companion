import unittest
from unittest.mock import patch
from server import developer_delegation as d


class DelegationTests(unittest.TestCase):
    def setUp(self):
        task = 'a' * 32
        self.ticket = {'task': task, 'id': 1017}
        self.request = {'id': 1017, 'from_session': 'freehand:' + task, 'to_session': 'xiaoshu:' + task,
                        'payload': {'task': task, 'goal': 'implement-freehand-v1',
                                    'proposal_id': 1016, 'patch': d.PATCH}}
        self.proposal = {'id': 1016, 'from_session': 'xiaoshu:' + d.PROPOSAL,
                         'to_session': 'freehand:' + d.PROPOSAL,
                         'payload': {'task': d.PROPOSAL, 'request_id': 1015, 'status': 'proposal',
                                     'sha256': 'c20c73024bb35e0f0e2a6b23b54c9be24c5f1d22ad99ec22b257e9ecc14a6528',
                                     'arm': '"freehand" => Some("freehand"),',
                                     'case': '("Freehand", "freehand"),'}}

    def test_decision(self):
        with patch.object(d, 'inbox', side_effect=[[self.request], [self.proposal], []]), \
             patch.object(d, 'exchange', return_value={'status': 'ok', 'id': 1018}) as send:
            reply = d.delegate(self.ticket)
            self.assertEqual(reply['payload']['backend'], 'codex')
            self.assertNotIn('prompt', reply['payload'])
            send.assert_called_once()

    def test_changed_proposal_or_duplicate_stops(self):
        for rows in ([[]], [[self.request], [{**self.proposal, 'payload': {}}]],
                     [[self.request], [self.proposal], [{'id': 1018}]]):
            with patch.object(d, 'inbox', side_effect=rows), patch.object(d, 'exchange') as send:
                with self.assertRaises(ValueError):
                    d.delegate(self.ticket)
                send.assert_not_called()
