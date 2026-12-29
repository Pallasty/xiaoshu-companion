"""C9 finite-prior experiments. No FINAL labels are available to the query selector."""

from __future__ import annotations

from collections import Counter
from itertools import product

from scripts.xdm_premises import Bits, Observation, Space
from scripts.xdm_relations import FINAL, FIT, WORLDS, Pattern

INITIAL: Space = ((1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 1, 1))
POOL = tuple(x for x in FIT if x not in INITIAL)
POLICIES = ('none', 'immediate', 'delay', 'independent', 'echo', 'decline')


def consistent(records: tuple[Observation, ...]) -> tuple[Pattern, ...]:
    return tuple(h for h in WORLDS if all(h.answer(r.case) == r.answer for r in records))


def choose(records: tuple[Observation, ...]) -> Bits | None:
    space = consistent(records)
    if not space:
        raise ValueError('inconsistent premises')

    def score(x: Bits) -> int:
        yes = sum(h.answer(x) for h in space)
        return yes * (len(space) - yes)

    pick = max(POOL, key=score)
    return pick if score(pick) else None


def decision(space: tuple[Pattern, ...], x: Bits) -> bool | None:
    answers = {h.answer(x) for h in space}
    return answers.pop() if len(answers) == 1 else None


def collect(world: Pattern, policy: str, flip: bool, other_flip: bool) -> tuple[tuple[Pattern, ...], int, bool, bool]:
    if policy not in POLICIES:
        raise ValueError('unknown confirmation method')
    base = tuple(Observation(x, world.answer(x)) for x in INITIAL)
    query = choose(base) if policy != 'none' else None
    if query is None:
        return consistent(base), 0, False, False
    first = world.answer(query) != flip
    if policy in ('delay', 'decline'):
        return consistent(base), 1 + int(policy == 'decline'), False, False
    if policy == 'independent' and (world.answer(query) != other_flip) != first:
        return consistent(base), 2, False, True
    # Echo is a second opinion with exactly the same error, not independent evidence.
    return consistent(base + (Observation(query, first),)), 1 + int(policy != 'immediate'), True, False


def experiment() -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {p: Counter() for p in POLICIES}
    plans = [(w, p, (1 if a else 4) * (1 if b else 4), *collect(w, p, a, b))
             for w, p, a, b in product(WORLDS, POLICIES, (False, True), (False, True))]
    for w, p, weight, space, queries, received, conflict in plans:
        c = counts[p]
        c['queries'] += queries * weight
        c['received'] += received * weight
        c['conflict'] += conflict * weight
        for x in FINAL:
            value = decision(space, x)
            actual = w.answer(x)
            c['unknown'] += weight * (value is None)
            c['determined'] += weight * (value is not None)
            c['wrong'] += weight * (value is not None and value != actual)
            c['outside_wrong'] += weight * (value is not None and value != (actual != (not any(x))))
    return {p: dict(c) for p, c in counts.items()}
