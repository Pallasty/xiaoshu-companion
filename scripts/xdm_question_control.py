"""Post-hoc counterfactual: all four perfect single-question choices."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3c11 import ROOT
from scripts.xdm_composition import FEW, FINAL, HELD, INPUTS, POOL, forward, learn, oracle
from scripts.xdm_premises import ALL
from scripts.xdm_routing import SEEDS
from scripts.xdm_symptoms import compatible, unanimous

PIN = 'c3976cff09b11fe45e5140d8a2131fb22e33d094d68e0b45ee90a2c2cc72fb6e'


def diagnostic() -> dict[str, Any]:
    if hashlib.sha256((ROOT / 'QUESTION.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('diagnostic protocol changed')
    scores = {str(q): Counter() for q in (*POOL, 'active', 'reverse')}
    for seed in SEEDS:
        support = np.array([[oracle(t, ALL[j]) for j in FEW] for t in HELD], dtype=float)
        start = learn(seed, np.tile(FEW, (len(HELD), 1)), support)
        original = forward(start, INPUTS[None])[0] >= .5
        for q in POOL:
            ids = np.tile((*FEW, q), (len(HELD), 1))
            y = np.column_stack((support, [oracle(t, ALL[q]) for t in HELD]))
            z = learn(seed, ids, y)
            predicted = forward(z, INPUTS[None])[0] >= .5
            for i, t in enumerate(HELD):
                space = compatible(FEW, support[i])
                yes = space[:, POOL].sum(axis=0)
                gains = yes * (len(space) - yes)
                winners = np.flatnonzero(gains == gains.max())
                keys = [str(q)]
                if q == POOL[winners[0]]:
                    keys.append('active')
                if q == POOL[winners[-1]]:
                    keys.append('reverse')
                vote = unanimous(compatible((*FEW, q), y[i]))
                for key in keys:
                    c = scores[key]
                    c['queries'] += 1
                    c['ties'] += len(winners) > 1
                    for j in FINAL:
                        target = oracle(t, ALL[j])
                        old = original[i, j] == target
                        new = predicted[i, j] == target
                        released = vote[j] == predicted[i, j]
                        c['wrong'] += int(not new)
                        c['gained'] += int(not old and new)
                        c['lost'] += int(old and not new)
                        c['determined'] += int(vote[j] >= 0)
                        c['released'] += int(released)
                        c['released_wrong'] += int(released and not new)
    mean = {k: sum(scores[str(q)][k] for q in POOL) / len(POOL) for k in scores['active']}
    return {'protocol': PIN, 'scores': scores, 'uniform_expectation': mean}


if __name__ == '__main__':
    print(json.dumps(diagnostic(), indent=2, sort_keys=True))
