"""C7A: one-question strategies and abstention under partial information."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from scripts.xdm_premises import ALL, Bits, Inquiry, Observation, Space, agreement, question

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c7'
PIN = '441e82a9713d53a684729a3029047d24ce48e3d85e5e0582c22402348b3dfb0f'
Report = dict[str, Any]
POLICIES = ('none', 'random', 'split', 'coverage', 'decline', 'opposite', 'guess', 'outside')


def verify_protocol() -> None:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')


def gold(world: Bits, x: Bits) -> bool:
    """Independent branch-form oracle for the finite rule family."""
    if x[3] and not world[3]:
        return False
    if x[2] and world[2]:
        return True
    return not any(x[i] > world[i] for i in (0, 1))


def prepare(world: Bits, observed: Space, policy: str, draw: int) -> tuple[Space, Bits | None]:
    if policy not in POLICIES or any(sum(x) > 2 for x in observed):
        raise ValueError('invalid evidence or policy')
    evidence = tuple(Observation(x, gold(world, x)) for x in observed)
    pool = tuple(x for x in ALL if sum(x) <= 2 and x not in observed)
    inquiry = Inquiry('synthetic', 1, evidence, pool)
    initial = inquiry.space
    if policy == 'random':
        query = pool[draw] if question(initial, pool, 'split') is not None else None
    elif policy in ('none', 'guess'):
        query = None
    else:
        query = question(initial, pool, 'coverage' if policy == 'coverage' else 'split')
    if query is not None:
        ticket = inquiry.ask(query)
        answer = None if policy == 'decline' else gold(world, query) != (policy == 'opposite')
        inquiry.reply(ticket, answer)
    return (initial[:1] if policy == 'guess' else inquiry.space), query


def benchmark() -> Report:
    verify_protocol()
    masks = tuple(((0, 0, 0, 0), *pair) for pair in combinations([x for x in ALL if sum(x) == 1 and not x[2]], 2))
    plans = [(h, i, method, draw, *prepare(h, observed, method, draw))
             for h in ALL for i, observed in enumerate(masks) for method in POLICIES for draw in range(7)]
    tests = tuple(x for x in ALL if sum(x) >= 3)
    frozen = [(h, i, method, draw, len(space), query, tuple(agreement(space, x) for x in tests))
              for h, i, method, draw, space, query in plans]
    counts: dict[str, Counter[str]] = {m: Counter() for m in POLICIES}
    traces = []
    for h, i, method, draw, n, query, decisions in frozen:
        c = counts[method]
        c['asked'] += int(query is not None)
        c['answers'] += int(query is not None and method != 'decline')
        c['all_known'] += int(None not in decisions)
        if method == 'random' or draw == 0:
            traces.append([h, i, method, draw, query, n, decisions])
        for x, proposed in zip(tests, decisions, strict=True):
            actual = gold(h, x) != (method == 'outside' and x == (1, 1, 1, 1))
            c['unknown'] += int(proposed is None)
            c['determined'] += int(proposed is not None)
            c['wrong'] += int(proposed is not None and proposed != actual)
            c['false_positive'] += int(proposed is True and not actual)
            c['false_negative'] += int(proposed is False and actual)
            c['unresolved_positive'] += int(proposed is None and actual)
            c['true_positive'] += int(proposed is True and actual)
    return {'protocol': PIN, 'cases': len(ALL) * len(masks), 'weight': 7, 'tests': tests,
            'counts': counts, 'trace': traces}


def render(report: Report) -> str:
    head = {k: v for k, v in report.items() if k != 'trace'}
    rows = ',\n'.join('    ' + json.dumps(r, sort_keys=True, allow_nan=False) for r in report['trace'])
    return json.dumps(head, sort_keys=True, indent=2)[:-2] + ',\n  "trace": [\n' + rows + '\n  ]\n}'


if __name__ == '__main__':
    print(render(benchmark()))
