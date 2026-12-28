"""One-generation, FIT-only search for complementary recurrent bits."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.benchmark_xdm_r4d3d3a import collisions
from scripts.xdm_decisionnet import DecisionNet, Labels
from scripts.xdm_loop_search import BANK, Layout, Model, states

POOL_SIZE = 4
Pair = tuple[int, int]


@dataclass(frozen=True)
class Proposal:
    layout: Layout
    ceiling: int
    evaluations: int
    perfect: int


class FitPool:
    """Cache singleton responses, not labels from future calibration or tests."""

    def __init__(self, streams: list[str], y: Labels) -> None:
        if y.shape != (len(streams),) or y.dtype.kind not in 'iu' or not np.isin(y, (0, 1)).all():
            raise ValueError('expected one binary label per stream')
        self.y = y.copy()
        self.core = states(streams)
        self.columns = np.stack([states(streams, (bit,))[:, -1] for bit in BANK])
        self.base = self.bound(())
        self.single = max(self.bound((i,)) for i in range(len(BANK)))
        counts = self.columns.sum(axis=1)
        balance = np.minimum(counts, len(y) - counts)
        self.ranked = tuple(sorted((i for i in range(len(BANK)) if balance[i]), key=lambda i: -balance[i]))

    def bound(self, indices: tuple[int, ...]) -> int:
        """The bits have independent updates, so cached columns compose exactly."""
        x = np.column_stack([self.core, *(self.columns[i] for i in indices)])
        return collisions(x, self.y)['ceiling']

    def shortlist(self, *, diverse: bool) -> tuple[int, ...]:
        """Collapse identical and complementary FIT partitions only for this generation."""
        chosen = []
        seen = set()
        for i in self.ranked:
            col = self.columns[i]
            signature = (col != col[0]).tobytes()
            if diverse and signature in seen:
                continue
            seen.add(signature)
            chosen.append(i)
            if len(chosen) == POOL_SIZE:
                break
        return tuple(chosen)

    def compare(self, pairs: list[Pair]) -> Proposal:
        best, layout, perfect = self.base, (), 0
        for i, j in pairs:
            if i == j or not (0 <= i < len(BANK) and 0 <= j < len(BANK)):
                raise ValueError('expected distinct bank indices')
            ceiling = self.bound((i, j))
            perfect += int(ceiling == len(self.y))
            if ceiling > best:
                best = ceiling
                layout = (BANK[i], BANK[j])
        return Proposal(layout if best > self.single else (), best, len(pairs), perfect)

    def propose(self, *, diverse: bool = True) -> Proposal:
        """Allow neutral singletons for one round; never admit them on novelty alone."""
        return self.compare(list(combinations(self.shortlist(diverse=diverse), 2)))


@dataclass(frozen=True)
class Trial:
    baseline: Model
    candidate: Model | None
    selected: Model
    baseline_correct: int
    candidate_correct: int | None


def validate(fit: list[str], y: Labels, layout: Layout, cal: list[str], truth: Labels) -> Trial:
    """Fit only on the proposal's training set. A failed candidate never replaces the base."""
    for rows, labels in ((fit, y), (cal, truth)):
        if (not rows or labels.shape != (len(rows),) or labels.dtype.kind not in 'iu'
                or not np.isin(labels, (0, 1)).all() or len(set(rows)) != len(rows)):
            raise ValueError('invalid binary partition')
    if set(fit).intersection(cal):
        raise ValueError('calibration overlaps training')
    unknown = np.full((len(fit), 2), np.nan)
    base = Model((), DecisionNet.fit(states(fit), y, unknown))
    before = int(np.count_nonzero(base.predict(cal) == truth))
    if not layout:
        return Trial(base, None, base, before, None)
    candidate = Model(layout, DecisionNet.fit(states(fit, layout), y, unknown))
    after = int(np.count_nonzero(candidate.predict(cal) == truth))
    passed = after == len(cal) and after > before
    return Trial(base, candidate, candidate if passed else base, before, after)
