"""Offline Muse/Qwen complementarity and prompt-only deterministic controls."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scripts import xdm_r4d3d2b3 as baseline
from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import OUTCOMES, _tokens
from scripts.collect_xdm_r4d3d2c import BUILD, design, manifest
from scripts.xdm_r4d3d_trace import validated
from scripts.xdm_r4d3d1 import Task, _decode, judge
from scripts.xdm_r4d3d2a import partitions, schedule
from scripts.xdm_r4d3d2c_rules import solve

Row = dict[str, Any]
METRICS = ('reason', 'latency_ms', 'prompt_tokens', 'completion_tokens')


def reference(tasks: tuple[Task, ...], split: str) -> list[dict[str, bool | None]]:
    """Join pilot via the original development schedule, never by family alone."""
    pilot = split == 'pilot'
    path = ROOT / 'benchmarks/xdm_r4d3d2b2/pairs.jsonl' if pilot else baseline.DEST / 'rows.jsonl'
    pairs = schedule(partitions(), 'development') if pilot else baseline.design()
    by_id = {}
    for pair, line in zip(pairs, path.read_text().splitlines(), strict=True):
        row = json.loads(line)
        if (row['family'], row['first']) != (pair.task.family, pair.first):
            raise ValueError('wrong reference order')
        if pilot and row['cohort'] != 'repeat':
            continue
        arms = {k: row[k] for k in ('off', 'on')} if pilot else row['arms']
        by_id[pair.task.task_id] = {k: a['correct'] for k, a in arms.items()}
    if by_id.keys() != {t.task_id for t in tasks}:
        raise ValueError('wrong comparison set')
    return [by_id[t.task_id] for t in tasks]


def public_rows(lines: Iterable[str], split: str) -> list[Row]:
    tasks = design(split)
    expected = ((t.task_id, 'low') for t in tasks)
    records = list(validated(expected, manifest(tasks, split)['plan'], lines, BUILD))
    rows = []
    for task, record in zip(tasks, records, strict=True):
        answer = record['answer']
        if record['reason'] == 'final' and '<|' in answer:
            raise ValueError('ambiguous Muse channel')
        row = {'family': task.family, **{k: record[k] for k in METRICS},
               'correct': None if answer is None else judge(task, answer).correct}
        if task.family == 'tool':
            value = _decode(answer, 16384) if record['reason'] == 'final' else None
            fields = type(value) is dict and value.keys() == task.target.keys()
            row['action_ok'] = None if answer is None else fields and value['action'] == task.target['action']
            row['binding_ok'] = None if answer is None else fields and all(
                value[key] == task.target[key] for key in ('site', 'ticket'))
        rows.append(row)
    return rows


def _check(task: Task, row: Row) -> None:
    extra = {'action_ok', 'binding_ok'} if task.family == 'tool' else set()
    if (type(row) is not dict or row.keys() != {'family', 'correct', *METRICS, *extra}
            or row['family'] != task.family or type(row['latency_ms']) is not int or row['latency_ms'] <= 0
            or type(row['reason']) is not str or row['reason'] not in OUTCOMES
            or type(row['correct']) is not (bool if OUTCOMES[row['reason']] == 'ok' else type(None))
            or (row['reason'] == 'invalid_json' and row['correct'] is not False)):
        raise ValueError('inconsistent public row')
    if extra and (any(type(row[k]) is not type(row['correct']) for k in extra)
                  or row['correct'] is not (row['action_ok'] and row['binding_ok'])
                  or (row['reason'] == 'invalid_json' and any(row[k] for k in extra))):
        raise ValueError('inconsistent tool labels')
    _tokens(row['prompt_tokens'])
    _tokens(row['completion_tokens'])


def _cell(labels: list[bool | None], muse: bool | None) -> str:
    if muse is None or None in labels:
        return 'unavailable'
    if any(labels):
        return 'both' if muse else 'qwen_only'
    return 'muse_only' if muse else 'neither'


def report(rows: list[Row], split: str) -> Row:
    tasks = design(split)
    refs = reference(tasks, split)
    cells = ('both', 'qwen_only', 'muse_only', 'neither', 'unavailable')
    any_cells = Counter(dict.fromkeys(cells, 0))
    on_cells = any_cells.copy()
    families: dict[str, Counter[str]] = {}
    qwen = union = 0
    for task, row, ref in zip(tasks, rows, refs, strict=True):
        _check(task, row)
        cell = _cell(list(ref.values()), row['correct'])
        any_cells[cell] += 1
        on_cells[_cell([ref['on']], row['correct'])] += 1
        families.setdefault(task.family, Counter())[cell] += 1
        qwen += any(ref.values())
        union += any(ref.values()) or row['correct'] is True
    known = [row['completion_tokens'] for row in rows if row['completion_tokens'] is not None]
    tools = [r for r in rows if r['family'] == 'tool']
    return {'design': manifest(tasks, split), 'qwen_any_pass': qwen, 'union_pass': union,
            'tools': {'n': len(tools), 'correct_action': sum(r['action_ok'] is True for r in tools),
                      'correct_binding': sum(r['binding_ok'] is True for r in tools)},
            'muse_pass': sum(r['correct'] is True for r in rows), 'vs_qwen_any': dict(any_cells),
            'vs_qwen_on': dict(on_cells), 'vs_any_by_family': {k: dict(v) for k, v in families.items()},
            'outcomes': dict(Counter(r['reason'] for r in rows)), 'token_records': len(known),
            'completion_tokens': sum(known) if known else None, 'latency_ms': sum(r['latency_ms'] for r in rows)}


def rules_report() -> Row:
    tasks = design('evaluation')
    refs = reference(tasks, 'evaluation')
    groups: dict[str, Counter[str]] = {}
    for task, ref in zip(tasks, refs, strict=True):
        answer = solve(task.prompt)
        group = groups.setdefault(task.family, Counter(n=0, answered=0, correct=0, qwen_any=0, additional=0))
        group['n'] += 1
        group['qwen_any'] += any(ref.values())
        if answer is not None:
            group['answered'] += 1
            ok = judge(task, answer).correct
            group['correct'] += ok
            group['additional'] += ok and not any(ref.values()) and None not in ref.values()
    return {k: dict(v) for k, v in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['pilot', 'evaluation'], default='pilot')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--trace', type=Path)
    source.add_argument('--public', type=Path)
    source.add_argument('--rules', action='store_true')
    parser.add_argument('--rows', action='store_true')
    args = parser.parse_args()
    if args.rows and not args.trace:
        parser.error('--rows requires --trace')
    if args.rules:
        print(json.dumps(rules_report(), sort_keys=True, indent=2))
        return
    if args.trace:
        if args.trace.resolve().is_relative_to(ROOT.resolve()):
            parser.error('private traces must stay outside repository')
        with args.trace.open(encoding='utf-8') as stream:
            rows = public_rows(stream, args.split)
    else:
        rows = [_decode(s, 4096) for s in args.public.read_text().splitlines()]
    summary = report(rows, args.split)
    if args.rows:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
