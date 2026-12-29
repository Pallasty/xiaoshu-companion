"""Offline C10 benchmark: contextual routing, conditional review and suffix replay."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from scripts.xdm_decisionnet import Array
from scripts.xdm_prefix import trial
from scripts.xdm_premises import Space
from scripts.xdm_relations import FINAL
from scripts.xdm_review import review
from scripts.xdm_routing import (
    FAMILIES, POOLS, SEEDS, STEPS, TASKS, consensus, dense_predict, design,
    hypotheses, initial, labels, routed, train_dense, train_gate,
)

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c10'
PIN = '006253effc82bbb1d44f8a0188b09fa622412c39d7ccb5cd8c292addf16d4a1e'
Report = dict[str, Any]


def encode(values: Array) -> str:
    return ''.join('?' if v == -1 else str(int(v)) for v in values)


def produce(seed: int, pool: Space) -> list[Report]:
    ctx, raw, bank = design(pool)
    y = labels(pool)
    gates = []
    for tied in (False, True):
        start = np.repeat(initial(seed, tied)[None], len(y), axis=0)
        gates.append(train_gate(start, np.ones((len(ctx), 1)) if tied else ctx, bank, y, STEPS))
    dense = train_dense(seed, np.column_stack((raw, bank)), y, 16)
    wide = train_dense(seed, raw, y, 80)
    cases = pool + FINAL
    _, inputs, features = design(cases)
    dense_pred = dense_predict(dense, np.column_stack((inputs, features)))
    wide_pred = dense_predict(wide, inputs)
    permutation = np.random.Generator(np.random.PCG64(seed + 9000)).permutation(30)
    random = initial(seed + 8000)
    records = []
    for i, row in enumerate(y):
        space = hypotheses(pool, row)
        actions = {'program': encode(consensus(space, cases)), 'dense': encode(dense_pred[i]),
                   'wide': encode(wide_pred[i])}
        routes = {}
        for name, z, k in (('soft', gates[0][i], 30), ('top1', gates[0][i], 1),
                           ('top3', gates[0][i], 3), ('shuffle', gates[0][i], 1),
                           ('random', random, 1), ('tied', gates[1][i], 1)):
            pred, indices = routed(z, cases, k, permutation if name == 'shuffle' else None)
            actions[name] = encode(pred)
            if name != 'soft':
                routes[name] = indices
        records.append({'task': i, 'seed': seed, 'actions': actions, 'routes': routes,
                        'compatible': space})
    return records


def score(records: list[Report], pool: Space) -> Report:
    totals: dict[str, Counter[str]] = {}
    family: dict[str, Counter[str]] = {}
    paired: dict[str, Counter[str]] = {}
    n = len(pool) + len(FINAL)
    expected = labels(pool + FINAL)
    for row in records:
        target = encode(expected[row['task']])
        errors = {}
        for name, prediction in row['actions'].items():
            c = totals.setdefault(name, Counter())
            mistakes = 0
            perfect = True
            for j, (obs, label) in enumerate(zip(prediction, target, strict=True)):
                wrong = obs != '?' and obs != label
                perfect &= obs == label
                if j % n < len(pool):
                    c['fit_wrong'] += wrong
                    c['fit_unknown'] += obs == '?'
                    continue
                fam = FAMILIES[TASKS[row['task']][j // n] % 5]
                f = family.setdefault(name + ':' + fam, Counter())
                f['wrong'] += wrong
                f['covered'] += obs != '?'
                f['total'] += 1
                c['covered'] += obs != '?'
                c['total'] += 1
                c['wrong'] += wrong
                if row['actions']['program'][j] == '?':
                    c['ambiguous'] += 1
                    c['ambiguous_wrong'] += wrong
                c['outside_wrong'] += obs != '?' and (wrong != (j % n == len(pool)))
                mistakes += wrong
            c['perfect'] += perfect
            if name in row['routes']:
                c['hits'] += sum(t in ids for t, ids in zip(TASKS[row['task']], row['routes'][name], strict=True))
            errors[name] = mistakes
        for name in ('dense', 'wide', 'top3', 'soft', 'tied', 'shuffle', 'random'):
            d = errors['top1'] - errors[name]
            paired.setdefault(name, Counter())['win' if d < 0 else 'loss' if d else 'tie'] += 1
    return {'methods': totals, 'family': family, 'top1_vs': paired}


def benchmark() -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    routing = {name: [r for seed in SEEDS for r in produce(seed, pool)] for name, pool in POOLS.items()}
    replay = [trial(task, seed, correct) for task, seed, correct in
              product(range(len(TASKS)), SEEDS, (True, False))]
    return {'protocol': PIN, 'review': review(),
            'routing': {name: score(rows, POOLS[name]) for name, rows in routing.items()},
            'traces': {**routing, 'replay': replay}}


def render(report: Report) -> str:
    sections = []
    for key, value in sorted(report.items()):
        if key == 'traces':
            continue
        sections.append(f'  "{key}": ' + json.dumps(value, sort_keys=True, allow_nan=False))
    traces = []
    for name, rows in report['traces'].items():
        entries = ',\n'.join('      ' + json.dumps(r, sort_keys=True, allow_nan=False) for r in rows)
        traces.append(f'    "{name}": [\n' + entries + '\n    ]')
    sections.append('  "traces": {\n' + ',\n'.join(traces) + '\n  }')
    return '{\n' + ',\n'.join(sections) + '\n}'


if __name__ == '__main__':
    print(render(benchmark()))
