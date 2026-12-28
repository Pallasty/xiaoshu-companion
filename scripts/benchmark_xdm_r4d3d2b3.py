"""B3 offline evaluation. Validate a private batch or recompute from public rows."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import OUTCOMES, _tokens
from scripts.xdm_r4d3d_trace import validated
from scripts.xdm_r4d3d1 import CELLS, EFFORTS, Task, _decode, judge
from scripts.xdm_r4d3d2b3 import POLICIES, TYPED, contract, design, manifest, route, steps

Row = dict[str, Any]
METRICS = ('reason', 'latency_ms', 'prompt_tokens', 'completion_tokens')
ARMS = (*EFFORTS, 'schema')


def _grade(task: Task, record: Row) -> Row:
    result = {k: record[k] for k in METRICS}
    answer = record['answer']
    result['correct'] = None if answer is None else judge(task, answer).correct
    result['conforms'] = None if answer is None else contract(task.family, answer)
    if task.family == 'tool':
        value = _decode(answer, 16384) if record['reason'] == 'final' else None
        result['action_correct'] = None if answer is None else (
            type(value) is dict and value.get('action') == task.target['action'])
    return result


def public_rows(lines: Iterable[str], build: str) -> list[Row]:
    """Validate all records before returning any redacted labels."""
    pairs = design()
    expected = ((t.task_id, arm) for t, arm in steps(pairs))
    records = list(validated(expected, manifest(pairs)['plan'], lines, build))
    grouped: dict[str, Row] = {p.task.task_id: {} for p in pairs}
    for (task, key), record in zip(steps(pairs), records, strict=True):
        grouped[task.task_id][key] = _grade(task, record)
    return [{'family': p.task.family, 'first': p.first, 'arms': grouped[p.task.task_id]} for p in pairs]


def _check_arm(arm: Row, tool: bool) -> None:
    labels = {'correct', 'conforms'} | ({'action_correct'} if tool else set())
    if type(arm) is not dict or arm.keys() != labels.union(METRICS):
        raise ValueError('unexpected measurement fields')
    reason = arm['reason']
    if (type(reason) is not str or reason not in OUTCOMES
            or type(arm['latency_ms']) is not int or arm['latency_ms'] < 1):
        raise ValueError('invalid outcome or latency')
    _tokens(arm['prompt_tokens'])
    _tokens(arm['completion_tokens'])
    expected_type = bool if OUTCOMES[reason] == 'ok' else type(None)
    if (any(type(arm[k]) is not expected_type for k in labels)
            or (reason == 'invalid_json' and any(arm[k] for k in labels))
            or (arm['correct'] and not all(arm[k] for k in labels))):
        raise ValueError('inconsistent public label')


def _calls(row: Row, policy: str) -> tuple[str, ...]:
    arms = row['arms']
    if policy == 'oracle':
        # Stable order is independent of collection order and JSON key ordering.
        return (min((e for e in ARMS if e in arms), key=lambda e: (
            arms[e]['correct'] is not True, arms[e]['latency_ms'])),)
    return route(policy, row['family'], arms['off']['conforms'] is True)


def _counts(arms: list[Row]) -> Row:
    return {'n': len(arms), 'completed': sum(a['correct'] is not None for a in arms),
            'conforming': sum(a['conforms'] is True for a in arms),
            'correct': sum(a['correct'] is True for a in arms)}


def _costs(attempts: list[Row]) -> Row:
    tokens = [a['completion_tokens'] for a in attempts if a['completion_tokens'] is not None]
    return {'requests': len(attempts), 'outcomes': dict(Counter(a['reason'] for a in attempts)),
            'latency_ms': sum(a['latency_ms'] for a in attempts) if attempts else None,
            'token_records': len(tokens), 'completion_tokens': sum(tokens) if tokens else None}


def _policy(rows: list[Row], policy: str, paired: bool) -> Row:
    calls = [_calls(row, policy) for row in rows]
    paths = [[row['arms'][a] for a in keys] for row, keys in zip(rows, calls, strict=True)]
    final = [path[-1] for path in paths]
    times = sorted(sum(a['latency_ms'] for a in path) for path in paths)
    result = {**_counts(final), **_costs([a for path in paths for a in path]),
              'arms': dict(Counter(a for keys in calls for a in keys)),
              'median_ms': median(times) if times else None,
              'p95_ms': times[ceil(len(times) * 0.95) - 1] if times else None}
    for name in ('tool', 'evidence'):
        group = [a for r, a in zip(rows, final, strict=True) if r['family'] == name]
        result[name] = _counts(group)
        if name == 'tool':
            result[name]['action_correct'] = sum(a['action_correct'] is True for a in group)
    if paired:
        off = [r['arms']['off'] for r in rows]
        result['gains_vs_off'] = sum(a['correct'] and not b['correct'] for a, b in zip(final, off, strict=True))
        result['losses_vs_off'] = sum(b['correct'] and not a['correct'] for a, b in zip(final, off, strict=True))
        result['delta_ms_vs_on'] = (sum(times) - sum(r['arms']['on']['latency_ms'] for r in rows)
                                    if rows else None)
    return result


def _cells(rows: list[Row], other: str) -> dict[str, int]:
    counts = Counter(dict.fromkeys((*CELLS.values(), 'unavailable'), 0))
    for row in rows:
        arms = row['arms']
        counts[CELLS.get((arms['off']['correct'], arms[other]['correct']), 'unavailable')] += 1
    return dict(counts)


def report(rows: list[Row], build: str) -> Row:
    """All tasks for effective passes; a separate common cohort for paired deltas."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,96}', build):
        raise ValueError('invalid build')
    pairs = design()
    for pair, row in zip(pairs, rows, strict=True):
        family = pair.task.family
        if (type(row) is not dict or row.keys() != {'family', 'first', 'arms'}
                or (row['family'], row['first']) != (family, pair.first)
                or type(row['arms']) is not dict
                or set(row['arms']) != set(ARMS if family in TYPED else EFFORTS)):
            raise ValueError('unexpected evaluation row')
        for arm in row['arms'].values():
            _check_arm(arm, family == 'tool')
    families = {}
    for name in sorted({r['family'] for r in rows}):
        group = [r for r in rows if r['family'] == name]
        families[name] = {'on_vs_off': _cells(group, 'on')}
        if name in TYPED:
            families[name]['schema_vs_off'] = _cells(group, 'schema')
        for key in sorted(group[0]['arms']):
            arms = [r['arms'][key] for r in group]
            families[name][key] = _counts(arms)
    common = [r for r in rows if all(a['correct'] is not None for a in r['arms'].values())]
    return {'build': build, 'design': manifest(pairs), 'mode': 'evaluation_only',
            'capture': _costs([a for row in rows for a in row['arms'].values()]),
            'on_vs_off': _cells(rows, 'on'), 'by_family': families,
            'all': {p: _policy(rows, p, False) for p in POLICIES},
            'common': {p: _policy(common, p, True) for p in POLICIES}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--trace', type=Path)
    inputs.add_argument('--public', type=Path)
    parser.add_argument('--build', required=True)
    parser.add_argument('--rows', action='store_true', help='emit redacted rows from private trace')
    args = parser.parse_args()
    if args.trace is not None:
        if args.trace.resolve().is_relative_to(ROOT.resolve()):
            parser.error('private trace must stay outside the project')
        with args.trace.open(encoding='utf-8') as stream:
            rows = public_rows(stream, args.build)
    else:
        if args.rows:
            parser.error('--rows requires --trace')
        with args.public.open(encoding='utf-8') as stream:
            rows = [_decode(line, 16384) for line in stream]
    summary = report(rows, args.build)
    if args.rows:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
    else:
        print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
