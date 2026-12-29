"""Post-hoc C10 prior shift and one extra perfect FIT observation per context."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import product
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3c10 import ROOT
from scripts.xdm_premises import Bits
from scripts.xdm_relations import FINAL, FIT
from scripts.xdm_routing import POOLS, TASKS, consensus, hypotheses, selected, truth

PIN = '477798a904f8ed44ca758d00732d50647d1f3654c90c388353bd4bb824484495'
SCARCE = POOLS['scarce']
UNUSED = tuple(x for x in FIT if x not in SCARCE)


def question(space: tuple[int, ...], index: int | None) -> Bits | None:
    if len(space) < 2:
        return None

    def score(x: Bits) -> int:
        yes = sum(selected(i, x) for i in space)
        return yes * (len(space) - yes)

    return max(UNUSED, key=score) if index is None else UNUSED[index]


def diagnose(shift: int, method: str, index: int | None = None) -> dict[str, int]:
    if method not in ('paired', 'free', 'ask'):
        raise ValueError('unknown prior')
    counts: Counter[str] = Counter()
    for a, b in TASKS:
        actual = (a, (b + shift) % 30)
        y = np.array([truth(i, x) for i in actual for x in SCARCE], dtype=float)
        left, right = hypotheses(SCARCE, y)
        if method == 'ask':
            refined = []
            for space, i in zip((left, right), actual, strict=True):
                x = question(space, index)
                if x is not None:
                    counts['questions'] += 1
                    answer = truth(i, x)
                    space = tuple(j for j in space if selected(j, x) == answer)
                refined.append(space)
            left, right = refined
        candidates = [(i, j) for i, j in product(left, right) if method != 'paired' or (i, j) in TASKS]
        counts['compatible_pairs'] += len(candidates)
        counts['empty_tasks'] += not candidates
        spaces = tuple(tuple(sorted({pair[c] for pair in candidates})) for c in range(2))
        action = consensus(spaces, FINAL)
        target = np.array([truth(i, x) for i in actual for x in FINAL])
        counts['covered'] += int((action != -1).sum())
        counts['wrong'] += int(((action != -1) & (action != target)).sum())
    return dict(counts)


def diagnostic() -> dict[str, Any]:
    if hashlib.sha256((ROOT / 'PRIOR.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('control protocol changed')
    fixed = [diagnose(0, 'ask', i) for i in range(len(UNUSED))]
    return {'protocol': PIN, 'active': diagnose(0, 'ask'), 'fixed': fixed,
            'uniform_mean': {k: sum(row[k] for row in fixed) / len(fixed) for k in fixed[0]},
            **{f'{m}_shift_{s}': diagnose(s, m) for m, s in product(('paired', 'free'), (0, 1))}}


if __name__ == '__main__':
    print(json.dumps(diagnostic(), sort_keys=True, indent=2))
