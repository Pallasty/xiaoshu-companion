"""C8 toy task-priority grammar, shared visible examples and host-only veto."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from scripts.xdm_decisionnet import Labels
from scripts.xdm_evidence import Key, Ledger, View
from scripts.xdm_parent import binary, rule
from scripts.xdm_premises import ALL, Bits, Observation
from scripts.xdm_revision import Census

BASE = ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0), (0, 0, 1, 1))
POOL = ((0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1))
HELD = tuple(x for x in ALL if sum(x) >= 3)
BRANCHES = ('base', 'random', 'active', 'declined', 'opposite', 'weak')


@dataclass(frozen=True)
class World:
    left: int
    right: int
    threshold: int

    def answer(self, x: Bits) -> bool:
        return x[self.left] + x[self.right] >= self.threshold


WORLDS = tuple(World(i, j, k) for i, j in combinations(range(4), 2) for k in (1, 2))


def compatible(rows: tuple[Observation, ...]) -> tuple[World, ...]:
    return tuple(h for h in WORLDS if all(h.answer(o.case) == o.answer for o in rows))


def choose(rows: tuple[Observation, ...]) -> Bits | None:
    space = compatible(rows)
    if not space:
        raise ValueError('conflicting evidence')

    def score(x: Bits) -> int:
        yes = sum(h.answer(x) for h in space)
        return yes * (len(space) - yes)

    query = max(POOL, key=score)
    return query if score(query) else None


def circuit(rows: tuple[Observation, ...], cases: tuple[Bits, ...]) -> tuple[bool | None, ...]:
    """Fixed threshold predictors feeding one recurrent survivor latch per hypothesis."""
    weights = np.zeros((4, len(WORLDS)), dtype=np.int64)
    for i, h in enumerate(WORLDS):
        weights[[h.left, h.right], i] = 1
    threshold = np.array([h.threshold for h in WORLDS])
    alive = np.ones(len(WORLDS), dtype=np.int64)
    for row in rows:
        fired = np.asarray(row.case) @ weights >= threshold
        alive = np.maximum(0, alive - (fired != row.answer))
    votes = (np.asarray(cases) @ weights >= threshold) @ alive
    total = int(alive.sum())
    return tuple(bool(n) if total and n in (0, total) else None for n in votes)


def consensus(rows: tuple[Observation, ...], cases: tuple[Bits, ...]) -> tuple[bool | None, ...]:
    space = compatible(rows)
    results = []
    for x in cases:
        votes = {h.answer(x) for h in space}
        results.append(votes.pop() if len(votes) == 1 else None)
    return tuple(results)


def encounter(world: World, branch: str, seed: int) -> tuple[Ledger, View, Bits | None]:
    if branch not in BRANCHES:
        raise ValueError('unknown branch')
    ledger = Ledger()
    for i, x in enumerate(BASE, 1):
        ledger.put(Key('board', 'seed', str(i)), Observation(x, world.answer(x)), observed=i, start=0)
    initial = ledger.aligned('board', at=5, known=5)
    query = None if branch == 'base' else choose(initial.observations)
    if query is not None and branch == 'random':
        rng = np.random.Generator(np.random.PCG64(seed * 100 + WORLDS.index(world)))
        query = POOL[int(rng.integers(len(POOL)))]
    if query is not None and branch != 'declined':
        reply = Observation(query, world.answer(query) != (branch == 'opposite'))
        ledger.put(Key('board', 'reply', '6'), reply, observed=6, start=0, trust=50 if branch == 'weak' else 100)
    return ledger, ledger.aligned('board', at=7, known=ledger.now), query


def dataset(rows: tuple[Observation, ...], split: str) -> Census:
    if split not in ('fit', 'final') or not rows:
        raise ValueError('invalid split')
    if any((o.case in HELD) != (split == 'final') for o in rows):
        raise ValueError('case in wrong split')
    old = binary(5)
    x, y = [], []
    for o, blocked in product(rows, (0, 1)):
        due, star, team, large = o.case
        x.append([due, star, blocked, team, large, 1, 0, 0])
        y.append(2 if blocked else (0 if o.answer else 3))
    features = np.vstack((np.pad(old, ((0, 0), (0, 3))), x))
    labels = np.concatenate((rule(old), y))
    features.flags.writeable = labels.flags.writeable = False
    return Census(1, split, features, labels, 0)


def guard(proposals: Labels, blocked: tuple[bool | None, ...]) -> Labels:
    """Only deny. Unknown prohibition is not evidence of permission."""
    if (proposals.shape != (len(blocked),) or any(b is not None and type(b) is not bool for b in blocked)):
        raise ValueError('invalid host inputs')
    return np.where([b is False for b in blocked], proposals, 2)
