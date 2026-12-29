"""C11 offline composition, visible warnings, query interventions and DAG replay."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts import xdm_branch_replay, xdm_question_loop
from scripts.xdm_composition import (
    BANK, FEW, FINAL, FIT, HELD, INPUTS, NARROW, TREES, WIDE, flat, forward, hard, learn, oracle,
)
from scripts.xdm_decisionnet import Array
from scripts.xdm_premises import ALL
from scripts.xdm_routing import SEEDS, dense_predict, train_dense
from scripts.xdm_symptoms import compatible, execution_mismatch, signals, unanimous

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c11'
PIN = '1f3632140be251d4f85d752ef082f399eb61908c055f1b4b9e1fdb20b01cec73'
Report = dict[str, Any]


def encode(values: Array) -> str:
    return ''.join('?' if v < 0 else str(int(v)) for v in values)


def prepare(seed: int, cases: tuple[int, ...], queries: dict[str, list[Report]]) -> list[Report]:
    y = np.array([[oracle(t, ALL[i]) for i in cases] for t in HELD], dtype=float)
    ids = np.tile(cases, (len(y), 1))
    z = learn(seed, ids, y)
    biased = learn(seed, ids, y, prior=True)
    predictions = {'soft': forward(z, INPUTS[None])[0] >= .5,
                   'prior': forward(biased, INPUTS[None])[0] >= .5,
                   'flat': flat(seed, cases, y) >= .5}
    for method, x, width in (('mlp', np.array(ALL, dtype=float), 64), ('dense', BANK, 16)):
        model = train_dense(seed, x[list(cases)], y, width)
        predictions[method] = dense_predict(model, x)
    routes = hard(z)
    perm = np.random.Generator(np.random.PCG64(seed + 9000)).permutation(len(TREES))
    random = int(np.random.Generator(np.random.PCG64(seed + 8000)).integers(len(TREES)))
    if cases == FEW:
        for key in queries:
            queries[key].extend(xdm_question_loop.prepare(seed, y, predictions['soft'], key == 'active'))
    rows = []
    for i, route in enumerate(routes):
        actions = {k: encode(v[i]) for k, v in predictions.items()}
        actions['hard'] = ''.join(str(oracle(route, x)) for x in ALL)
        actions['shuffle'] = encode(BANK[:, perm[TREES.index(route)]])
        actions['random'] = encode(BANK[:, random])
        broad, narrow = compatible(cases, y[i]), compatible(cases, y[i], NARROW)
        actions['wide'] = encode(unanimous(broad))
        actions['narrow'] = encode(unanimous(narrow))
        alerts = []
        for j in FINAL:
            flags = signals(broad, narrow, j, int(actions['soft'][j]))
            alerts.append([name for name, on in asdict(flags).items() if name != 'masked' and on])
            actions['masked'] = actions.get('masked', '') + encode(np.array([flags.masked]))
        rows.append({'seed': seed, 'task': i, 'tree': route, 'actions': actions,
                     'alerts': alerts, 'spaces': [len(broad), len(narrow)]})
    return rows


def evaluate(rows: list[Report], cases: tuple[int, ...]) -> Report:
    methods: dict[str, Counter[str]] = {}
    warnings: Counter[str] = Counter()
    for row in rows:
        tree = HELD[row['task']]
        truth = ''.join(str(oracle(tree, x)) for x in ALL)
        actions = row['actions']
        warnings['exact_tree'] += tree == row['tree']
        warnings['exact_function'] += actions['hard'] == truth
        warnings['empty_narrow_tasks'] += not row['spaces'][1]
        for name, pred in actions.items():
            c = methods.setdefault(name, Counter())
            if name != 'masked':
                c['fit_wrong'] += sum(pred[i] not in ('?', truth[i]) for i in cases)
                c['fit_unknown'] += sum(pred[i] == '?' for i in cases)
            perfect = True
            for k, i in enumerate(FINAL):
                value = pred[k] if name == 'masked' else pred[i]
                wrong = value not in ('?', truth[i])
                c['wrong'] += wrong
                c['covered'] += value != '?'
                c['wrong_on_consensus'] += wrong and actions['wide'][i] != '?'
                perfect &= value == truth[i]
            c['perfect_final'] += perfect
        for j, alerts in zip(FINAL, row['alerts'], strict=True):
            warnings.update(alerts)
            if actions['narrow'][j] not in ('?', truth[j]):
                warnings['narrow_wrong'] += 1
                warnings['warned_wrong'] += 'unsupported' in alerts
            warnings['outside_wide_wrong'] += actions['wide'][j] not in ('?', str(int(truth[j]) ^ (j == 0)))
        proposal = ''.join(actions['soft'][i] for i in FINAL)
        delivered = str(1 - int(proposal[0])) + proposal[1:]
        warnings['execution_detected'] += execution_mismatch(proposal, delivered) == [0]
    return {'methods': methods, 'signals': warnings}


def benchmark() -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    queries: dict[str, list[Report]] = {'active': [], 'fixed': []}
    pools = {'few': FEW, 'full': FIT}
    tracks = {name: [r for seed in SEEDS for r in prepare(seed, cases, queries)] for name, cases in pools.items()}
    source = {tuple(x) for x in NARROW}
    target = {tuple(oracle(t, x) for x in ALL) for t in HELD}
    return {'protocol': PIN, 'functions': {'wide': len(WIDE), 'source': len(source),
            'target': len(target), 'overlap': len(target & source)},
            'composition': {n: evaluate(rows, pools[n]) for n, rows in tracks.items()},
            'feedback': {n: xdm_question_loop.score(rows) for n, rows in queries.items()},
            'traces': {**tracks, **queries, 'dag': xdm_branch_replay.experiments()}}


def render(data: Report) -> str:
    parts = []
    for name, rows in data['traces'].items():
        body = ',\n'.join('      ' + json.dumps(r, sort_keys=True, allow_nan=False) for r in rows)
        parts.append(f'    "{name}": [\n' + body + '\n    ]')
    head = json.dumps({k: v for k, v in data.items() if k != 'traces'}, indent=2, sort_keys=True, allow_nan=False)
    return head[:-2] + ',\n  "traces": {\n' + ',\n'.join(parts) + '\n  }\n}'


if __name__ == '__main__':
    print(render(benchmark()))
