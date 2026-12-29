"""C11 feedback interventions. Refit once per distinct usable answer, then enumerate mass."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from scripts.xdm_composition import FEW, FINAL, HELD, INPUTS, forward, learn, oracle
from scripts.xdm_decisionnet import Array
from scripts.xdm_premises import ALL
from scripts.xdm_review import mass
from scripts.xdm_symptoms import compatible, question, unanimous

# questions, mass for correct / flipped / unaccepted reply, denominator 100
POLICIES = {'none': (0, 0, 0, 100), 'perfect': (1, 100, 0, 0), 'noisy': (1, 80, 20, 0),
            'decline': (1, 0, 0, 100), **{
                f'double_{q}/4': (2, mass(q, False, False), mass(q, True, True), 2 * mass(q, True, False))
                for q in (0, 2, 4)}}
Record = dict[str, Any]


def decisions(pred: Array, space: Array) -> tuple[str, str]:
    vote = unanimous(space)
    raw = ''.join(str(int(pred[j])) for j in FINAL)
    guarded = ''.join(str(int(pred[j])) if pred[j] == vote[j] else '?' for j in FINAL)
    return raw, guarded


def prepare(seed: int, y: Array, baseline: Array, active: bool) -> list[Record]:
    rows = []
    examples = []
    answers = []
    jobs = []
    for i, support in enumerate(y):
        space = compatible(FEW, support)
        pick = question(space, active)
        row: Record = {'task': i, 'seed': seed, 'pick': pick, 'base': decisions(baseline[i], space)}
        rows.append(row)
        if pick is None:
            continue
        for answer in (0, 1):
            remaining = space[space[:, pick] == answer]
            if len(remaining):
                examples.append((*FEW, pick))
                answers.append((*support, answer))
                jobs.append((row, str(answer), remaining))
    if jobs:
        z = learn(seed, np.array(examples, dtype=np.int64), np.array(answers, dtype=float))
        pred = forward(z, INPUTS[None])[0] >= .5
        for (row, key, remaining), actions in zip(jobs, pred, strict=True):
            row[key] = decisions(actions, remaining)
    return rows


def score(rows: list[Record]) -> dict[str, dict[str, float]]:
    totals: dict[str, Counter[str]] = {}
    for row in rows:
        tree = HELD[row['task']]
        target = ''.join(str(oracle(tree, ALL[j])) for j in FINAL)
        pick = row['pick']
        for name, plan in POLICIES.items():
            questions, correct, flipped, rejected = POLICIES['none'] if pick is None else plan
            for idx, kind in enumerate(('raw', 'guarded')):
                c = totals.setdefault(name + ':' + kind, Counter())
                c['questions'] += questions * 100
                for flip, weight in enumerate((correct, flipped, rejected)):
                    if not weight:
                        continue
                    key = 'base' if flip == 2 else str(oracle(tree, ALL[pick]) ^ flip)
                    admitted = key != 'base' and key in row
                    c['trained'] += weight * admitted
                    c['bad_training'] += weight * (admitted and flip == 1)
                    result = row.get(key, row['base'])[idx]
                    for old, new, label in zip(row['base'][idx], result, target, strict=True):
                        c['unknown'] += weight * (new == '?')
                        c['wrong'] += weight * (new != '?' and new != label)
                        c['covered'] += weight * (new != '?')
                        c['gained'] += weight * (old != label and new == label)
                        c['lost'] += weight * (old == label and new != label)
    return {k: {**{metric: value / 100 for metric, value in c.items()},
                'cost': (4 * c['unknown'] + 24 * c['wrong'] + c['questions']) / 400}
            for k, c in totals.items()}
