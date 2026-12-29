"""Finite-prior cost-sensitive review under shared errors (C10, offline)."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import product

from scripts.xdm_crosscheck import INITIAL, choose, consistent, decision
from scripts.xdm_premises import Observation
from scripts.xdm_relations import FINAL, WORLDS, Pattern

ACTIONS = ('none', 'single', 'review')
POLICIES = (*ACTIONS, 'impact', 'assume_independent')
Records = tuple[Observation, ...]


def mass(q: int, first: bool, second: bool) -> int:
    """Joint error flags, denominator 100; copy probability q/4."""
    if q not in range(5):
        raise ValueError('invalid correlation grid')
    a, b = (1 if first else 4), (1 if second else 4)
    return a * ((4 - q) * b + 5 * q * (first == second))


@lru_cache(maxsize=256)
def outcomes(records: Records, world: Pattern, action: str, q: int) -> tuple[int, ...]:
    """Return expected counts times 100 for a fixed hypothetical world."""
    if action not in ACTIONS:
        raise ValueError('unknown review policy')
    x = None if action == 'none' else choose(records)
    queries = conflicts = determined = wrong = 0
    for a, b in product((False, True), repeat=2):
        weight = mass(q, a, b)
        effective = records
        if x is not None:
            queries += weight * (1 + (action == 'review'))
            if action == 'review' and a != b:
                conflicts += weight
            else:
                effective += (Observation(x, world.answer(x) != a),)
        space = consistent(effective)
        for case in FINAL:
            value = decision(space, case)
            determined += weight * (value is not None)
            wrong += weight * (value is not None and value != world.answer(case))
    return queries, conflicts, determined, wrong


def cost(row: tuple[int, ...], loss: int) -> int:
    queries, _, known, wrong = row
    return queries + 4 * (100 * len(FINAL) - known + loss * wrong)


def select(records: Records, q: int, loss: int) -> str:
    """Plan using only the uniform compatible prior, before seeing either reply."""
    space = consistent(records)
    if not space:
        raise ValueError('inconsistent prior')
    return min(ACTIONS, key=lambda a: sum(cost(outcomes(records, h, a, q), loss) for h in space))


def review() -> list[dict[str, int | float | str]]:
    rows = []
    for loss, q, policy in product((2, 6), range(5), POLICIES):
        c: Counter[str] = Counter()
        for world in WORLDS:
            records = tuple(Observation(x, world.answer(x)) for x in INITIAL)
            action = policy if policy in ACTIONS else select(records, q if policy == 'impact' else 0, loss)
            c[action] += 1
            outcome = outcomes(records, world, action, q)
            c['cost'] += cost(outcome, loss)
            for name, value in zip(('questions', 'conflicts', 'covered', 'wrong'), outcome, strict=True):
                c[name] += value
        rows.append({'loss': loss, 'rho': q / 4, 'policy': policy, 'cost': c['cost'] / 400,
                     **{a: c[a] for a in ACTIONS},
                     **{k: c[k] / 100 for k in ('questions', 'conflicts', 'covered', 'wrong')}})
    return rows
