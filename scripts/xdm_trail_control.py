"""Post-hoc replay of frozen C6 fixed routes; no training or candidate reevaluation."""

from __future__ import annotations

import hashlib
import json

from scripts.benchmark_xdm_r4d3d3c6 import ROOT, Report
from scripts.xdm_desks import TABLES, encode, examples

PINS = {'results.json': '6f5c52bfb784e782f71b13032e015304cea4721f12c15b9a7a9d8f74216b91ed',
        'CONTROL.md': '3e845bb70ed6c31547893caa5364898406a8adaa7e03ba4cde08eb2ce8a9ca4a'}


def witness() -> dict[str, int]:
    """Competing specification: no active read for U+S alone."""
    different = {}
    for split in ('fit', 'dev', 'final'):
        count = 0
        for stream, answer in examples('rare', split, 2):
            other = 3 if encode(stream, True) == (1, 0, 0, 1, 0, 1, 0, 0) else answer
            count += int(other != answer)
        different[split] = count
    return different


def control() -> Report:
    for file, pin in PINS.items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != pin:
            raise ValueError(f'input changed: {file}')
    records = json.loads((ROOT / 'results.json').read_text())['episodes']
    runs = []
    for record in records:
        if record['task'] not in TABLES:
            continue
        policies = record['policies']
        diary = policies['diary']
        cost = policies['row']['days'][0]['attempts'][0]['mac']
        order = []
        nominee = None
        for fixed in ('thaw', 'expert'):
            attempt = policies[fixed]['days'][1]['attempts'][0]
            order.append(fixed)
            cost += attempt['mac']
            if attempt['passed']:
                nominee = fixed
                break
        status = 'no_nominee'
        if nominee:
            chosen = policies[nominee]
            if chosen['nominee'] != nominee:
                raise ValueError('missing fixed-route result')
            # Subtract its development charges to recover only the admission charge.
            cost += chosen['total_mac'] - sum(d['attempts'][0]['mac'] for d in chosen['days'])
            status = chosen['status']
        runs.append({'seed': record['seed'], 'task': record['task'], 'order': order, 'nominee': nominee,
                     'status': status, 'total_mac': cost,
                     'order_diff': order != [a['method'] for a in diary['days'][1]['attempts']],
                     'nominee_diff': nominee != diary['nominee'],
                     'accepted_diff': (status == 'accepted') != (diary['status'] == 'accepted')})
    return {'pins': PINS, 'rare_disagreements': witness(), 'runs': runs,
            'accepted': sum(r['status'] == 'accepted' for r in runs),
            **{k: sum(r[k] for r in runs) for k in ('total_mac', 'order_diff', 'nominee_diff', 'accepted_diff')}}


if __name__ == '__main__':
    print(json.dumps(control(), ensure_ascii=False, indent=2, sort_keys=True))
