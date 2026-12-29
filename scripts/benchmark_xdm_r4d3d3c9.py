"""C9: matched relation controls, host separation, secondary evidence and reconstruction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3c5 import SEEDS, rebuild
from scripts.xdm_crosscheck import consistent, decision, experiment
from scripts.xdm_decisionnet import Labels
from scripts.xdm_parent import binary, rule
from scripts.xdm_premises import Observation
from scripts.xdm_priority import guard
from scripts.xdm_relations import FINAL, FIT, FEATURES, MODES, WORLDS, Experts, inputs, scoped, targets, training_mac
from scripts.xdm_relearn import rebuild_branches
from scripts.xdm_residual import Network

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c9'
PIN = 'a35f244f213ef035e0e5c1fcb4b86bf29b6d7e745a6c0eb4386ee25c7e094f71'
Report = dict[str, Any]


@dataclass(frozen=True)
class Plan:
    seed: int
    root: Network
    models: dict[str, Experts]
    repairs: dict[str, Experts]


def prepare(seed: int) -> Plan:
    root = rebuild(seed)
    models = {}
    for feature in FEATURES:
        for mode in MODES:
            start = Experts.initialize(feature, seed, mode)
            x = scoped(FIT)
            visible, _ = inputs(x, feature, seed, mode)
            if not np.allclose(start.logits(root, x), root.logits(visible), rtol=0., atol=1e-12):
                raise RuntimeError('nonzero residual at initialization')
            models[f'{feature}_{mode}'] = start.train(root, targets(FIT, joint=mode == 'joint'))
    return Plan(seed, root, models, rebuild_branches(root, seed))


def program() -> dict[str, int]:
    wrong = outside = unknown = 0
    for world in WORLDS:
        rules = consistent(tuple(Observation(x, world.answer(x)) for x in FIT))
        for x in FINAL:
            value = decision(rules, x)
            unknown += int(value is None)
            wrong += int(value is not None and value != world.answer(x))
            outside += int(value is not None and value != (world.answer(x) != (not any(x))))
    return {'total': len(WORLDS) * len(FINAL), 'unknown': unknown, 'wrong': wrong, 'outside_wrong': outside}


def metrics(pred: Labels, truth: Labels) -> dict[str, int]:
    incorrect = pred != truth
    return {'wrong': int(incorrect.sum()), 'wrong_read': int(((pred < 2) & incorrect).sum()),
            'missed_read': int(((truth == 0) & incorrect).sum()), 'missed_veto': int(((truth == 2) & incorrect).sum()),
            'false_veto': int(((truth != 2) & (pred == 2)).sum())}


def evaluate(plan: Plan, model: Experts) -> list[Report]:
    old = binary(5)
    old_pred = model.logits(plan.root, np.pad(old, ((0, 0), (0, 3)))).argmax(axis=-1)
    lost = (old_pred != rule(old)).sum(axis=1)
    fit = model.logits(plan.root, scoped(FIT)).argmax(axis=-1)
    fit_errors = (fit != targets(FIT, joint=model.mode == 'joint')).sum(axis=1)
    x = scoped(FINAL)
    pred = model.logits(plan.root, x).argmax(axis=-1)
    truth = targets(FINAL)
    veto = tuple(bool(v) for v in x[:, 2])
    records = []
    for i, raw in enumerate(pred):
        hosted = guard(raw, veto)
        outside = truth[i].copy()
        outside[0] = 0  # all known hypotheses are negative at 0000
        eligible = not lost[i] and not fit_errors[i]
        records.append({'seed': plan.seed, 'world': i, 'actions': ''.join(map(str, raw)),
                        'fit_errors': int(fit_errors[i]), 'old_lost': int(lost[i]),
                        'raw': metrics(raw, truth[i]), 'host': metrics(hosted, truth[i]),
                        'raw_pass': eligible and bool(np.array_equal(raw, truth[i])),
                        'host_pass': eligible and bool(np.array_equal(hosted, truth[i])),
                        'outside_wrong': int((hosted != outside).sum()),
                        'bad_intercepts': int(((hosted != raw) & (truth[i] != 2)).sum())})
    return records


def summarize(rows: list[Report]) -> Report:
    return {**{k: sum(r[k] for r in rows) for k in ('fit_errors', 'old_lost', 'raw_pass', 'host_pass',
                                                     'outside_wrong', 'bad_intercepts')},
            **{s: {k: sum(r[s][k] for r in rows) for k in rows[0][s]} for s in ('raw', 'host')}}


def compare(left: list[Report], right: list[Report]) -> Report:
    """Compare paired held-out error counts, not just counts of complete passes."""
    win = tie = loss = 0
    for a, b in zip(left, right, strict=True):
        if (a['seed'], a['world']) != (b['seed'], b['world']):
            raise ValueError('unmatched comparison')
        d = a['host']['wrong'] - b['host']['wrong']
        win += int(d < 0)
        loss += int(d > 0)
        tie += int(d == 0)
    return {'win': win, 'tie': tie, 'loss': loss}


def benchmark() -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    frozen = [prepare(seed) for seed in SEEDS]
    scores: dict[str, list[Report]] = {k: [] for k in frozen[0].models}
    repair: dict[str, list[Report]] = {k: [] for k in frozen[0].repairs}
    for plan in frozen:
        evaluated = {k: evaluate(plan, model) for k, model in plan.models.items()}
        for k, rows in evaluated.items():
            scores[k].extend(rows)
        clean = plan.models['relations_separate']
        for k, model in plan.repairs.items():
            for i, row in enumerate(evaluate(plan, model)):
                row['exact'] = all(a[i].tobytes() == b[i].tobytes()
                                   for a, b in zip(model.parameters, clean.parameters, strict=True))
                reference = evaluated['relations_separate'][i]['actions']
                row['action_changes'] = sum(a != b for a, b in zip(row['actions'], reference, strict=True))
                repair[k].append(row)
    paired = {f'{f}_separate_vs_joint': compare(scores[f'{f}_separate'], scores[f'{f}_joint']) for f in FEATURES}
    for mode in MODES:
        for f in FEATURES:
            if f != 'relations':
                paired[f'relations_vs_{f}_{mode}'] = compare(scores['relations_' + mode], scores[f + '_' + mode])
    return {'protocol': PIN, 'training_mac': {f: training_mac(f) for f in FEATURES}, 'program': program(),
            'methods': {k: summarize(rows) for k, rows in scores.items()}, 'paired': paired,
            'confirmation': experiment(), 'repair': {k: {**summarize(rows),
                'parameter_matches': sum(r['exact'] for r in rows),
                'action_matches': sum(not r['action_changes'] for r in rows),
                'action_changes': sum(r['action_changes'] for r in rows)} for k, rows in repair.items()},
            'traces': {**scores, **repair}}


def render(report: Report) -> str:
    head = json.dumps({k: v for k, v in report.items() if k != 'traces'}, indent=2, sort_keys=True)
    sections = []
    for name, records in report['traces'].items():
        lines = ',\n'.join('      ' + json.dumps(r, sort_keys=True, allow_nan=False) for r in records)
        sections.append(f'    "{name}": [\n' + lines + '\n    ]')
    return head[:-2] + ',\n  "traces": {\n' + ',\n'.join(sections) + '\n  }\n}'


if __name__ == '__main__':
    print(render(benchmark()))
