"""Foreground P3-B: request one reviewed implementation; no shell or household entry point."""
import json
import re
import sys

from .developer_review import exchange, inbox, match

PROPOSAL = '83321a96c01be960b3b41424806f0090'
PATCH = '3cf2a5f5c98e7bebdd7756039e51d71c8a170c3dd3e1fad2cb83f509f0dc1510'


def delegate(ticket: dict) -> dict:
    task, mid = ticket['task'], ticket['id']
    if not re.fullmatch('[a-f0-9]{32}', task) or type(mid) is not int or mid <= 1016:
        raise ValueError('invalid handoff')
    host, worker = 'freehand:' + task, 'xiaoshu:' + task
    request = {'task': task, 'goal': 'implement-freehand-v1', 'proposal_id': 1016, 'patch': PATCH}
    rows = inbox(worker)
    if len(rows) != 1 or not match(rows[0], mid, host, worker, request):
        raise ValueError('unmatched implementation request')
    # Only a known local P3-A result may become a delegation. Do not copy raw model text.
    proposals = inbox('freehand:' + PROPOSAL)
    expected = {'task': PROPOSAL, 'request_id': 1015, 'status': 'proposal',
                'sha256': 'c20c73024bb35e0f0e2a6b23b54c9be24c5f1d22ad99ec22b257e9ecc14a6528',
                'arm': '"freehand" => Some("freehand"),', 'case': '("Freehand", "freehand"),'}
    if len(proposals) != 1 or not match(proposals[0], 1016, 'xiaoshu:' + PROPOSAL,
                                        'freehand:' + PROPOSAL, expected):
        raise ValueError('missing or changed P3-A proposal')
    if inbox(host):
        raise ValueError('already delegated')
    decision = {'task': task, 'request_id': mid, 'status': 'delegate', 'backend': 'codex',
                'patch': PATCH, 'scope': 'detached-worktree', 'check': 'ab-mcp-lib'}
    ack = exchange(7878, '/agent/messages', {'from_session': worker, 'to_session': host,
                                             'payload': decision})
    if ack.get('status') != 'ok' or type(ack.get('id')) is not int or ack['id'] <= mid:
        raise RuntimeError('unknown delegation outcome')
    return {'id': ack['id'], 'payload': decision}


if __name__ == '__main__':
    print(json.dumps(delegate(json.loads(sys.stdin.read(1024)))))
