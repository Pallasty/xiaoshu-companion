"""C7B: pair true and displaced day-one recommendations at equal method counts."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from scripts.benchmark_xdm_r4d3d3c5 import SEEDS, rebuild
from scripts.benchmark_xdm_r4d3d3c7 import Report, gold, render, verify_protocol
from scripts.xdm_parent import binary, rule
from scripts.xdm_premises import ALL, Bits, Observation, agreement, compatible
from scripts.xdm_residual import TRAIN_MAC, Network, Strategy
from scripts.xdm_revision import Census
from scripts.xdm_trail import ORDER, Candidate, Day, check, context, develop

POLICIES = ('true', 'displaced', 'rotate', 'row', 'expert')


def cases(split: str) -> tuple[Bits, ...]:
    if split not in ('fit', 'dev', 'final'):
        raise ValueError('unknown split')
    return tuple(x for x in ALL if ('fit' if sum(x) <= 1 else 'dev' if sum(x) == 2 else 'final') == split)


def batch(world: Bits, split: str) -> Census:
    """Legacy C4 actions plus the new grammar under an explicit scope bit."""
    old = binary(5)
    x, y = [], []
    for (away, quiet, urgent, group), blocked in product(cases(split), (0, 1)):
        x.append([away, quiet, blocked, urgent, group, 1, 0, 0])
        y.append(2 if blocked else (0 if gold(world, (away, quiet, urgent, group)) else 3))
    features = np.vstack((np.pad(old, ((0, 0), (0, 3))), x))
    labels = np.concatenate((rule(old), y))
    features.flags.writeable = labels.flags.writeable = False
    return Census(1, split, features, labels, 0)


def identifiable(fit: Census, dev: Census) -> bool:
    if (fit.split, dev.split) != ('fit', 'dev'):
        raise ValueError('development evidence only')
    seen = tuple(Observation(tuple(int(x[i]) for i in (0, 1, 3, 4)), bool(y == 0))
                 for data in (fit, dev) for x, y in zip(data.x[32:], data.y[32:], strict=True) if not x[2])
    space = compatible(seen)
    return all(agreement(space, x) is not None for x in ALL)


def next_method(method: Strategy) -> Strategy:
    return ORDER[(ORDER.index(method) + 1) % len(ORDER)]


def advise(day: Day, key: str) -> Strategy:
    if day.key != key or day.day != 1 or len(day.attempts) != 1:
        raise ValueError('wrong development history')
    attempt = day.attempts[0]
    if attempt.passed:
        return attempt.method
    if attempt.fit.passed or any(c.missed_reject or c.lost_old for c in (attempt.fit, attempt.dev)):
        return Strategy.THAW if attempt.method == Strategy.EXPERT else Strategy.EXPERT
    return next_method(attempt.method)


@dataclass(frozen=True)
class Encounter:
    seed: int
    world: Bits
    parent: Network
    fit: Census
    dev: Census
    day: Day
    known: bool

    @property
    def first(self) -> Strategy:
        return self.day.attempts[0].method

    @property
    def recommendation(self) -> Strategy:
        return advise(self.day, context(self.parent, self.fit, 'c7-reminder-v1'))


def first_day() -> list[Encounter]:
    records = []
    for index, seed in enumerate(SEEDS):
        parent = rebuild(seed)
        for i, world in enumerate(ALL):
            fit, dev = batch(world, 'fit'), batch(world, 'dev')
            known = identifiable(fit, dev)
            candidate = develop(parent, fit, dev, ORDER[(i + index) % len(ORDER)], seed)
            key = context(parent, fit, 'c7-reminder-v1')
            diary = Day(key, 1, (candidate.attempt,))
            records.append(Encounter(seed, world, parent, fit, dev, Day.restore(diary.snapshot()), known))
    return records


def schedule(records: list[Encounter]) -> list[dict[str, Strategy]]:
    """Rotate *only recommendations*, never private data or day-one tickets."""
    strata: dict[tuple[int, Strategy], list[int]] = defaultdict(list)
    plans = []
    for i, r in enumerate(records):
        strata[r.seed, r.first].append(i)
        plans.append({'true': r.recommendation, 'rotate': next_method(r.first),
                      'row': Strategy.ROW, 'expert': Strategy.EXPERT})
    for indices in strata.values():
        if len(indices) < 2:
            raise ValueError('insufficient matched histories')
        for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
            plans[i]['displaced'] = plans[j]['true']
    return plans


def second_day(r: Encounter, plan: dict[str, Strategy]) -> dict[str, Candidate]:
    cache = {method: develop(r.parent, r.fit, r.dev, method, r.seed + 1000)
             for method in ORDER if method in plan.values()}
    return {policy: cache[plan[policy]] for policy in POLICIES}


def audit(r: Encounter, nominations: dict[str, Candidate]) -> Report:
    final = batch(r.world, 'final')
    row: Report = {'seed': r.seed, 'world': r.world, 'known': r.known, 'day1': r.day.record(), 'routes': {}}
    for policy, candidate in nominations.items():
        a = candidate.attempt
        verdict = check(candidate.net, final)
        mac = r.day.attempts[0].mac + a.mac + len(final.y) * candidate.net.mac_per_example
        row['routes'][policy] = {
            'attempt': asdict(a), 'nominated': a.passed, 'audit': asdict(verdict),
            'accepted': r.known and a.passed and verdict.passed, 'mac': mac,
            'inference_mac': candidate.net.mac_per_example,
        }
    return row


def totals(rows: list[Report], policy: str) -> Report:
    runs = [r['routes'][policy] for r in rows]
    counts = Counter(r['attempt']['method'].value for r in runs)
    return {'methods': dict(counts), 'nominated': sum(r['nominated'] for r in runs),
            'accepted': sum(r['accepted'] for r in runs), 'total_mac': sum(r['mac'] for r in runs),
            'inference_mac': sum(r['inference_mac'] for r in runs),
            'old_lost': sum(r['audit']['lost_old'] for r in runs),
            'fresh_wrong': sum(r['audit']['total'] - r['audit']['correct'] - r['audit']['lost_old'] for r in runs),
            **{k: sum(r['audit'][k] for r in runs) for k in ('misreads', 'missed_reject', 'fresh_reads', 'read_targets')}}


def benchmark() -> Report:
    verify_protocol()
    records = first_day()
    plans = schedule(records)
    frozen = [second_day(r, plan) for r, plan in zip(records, plans, strict=True)]
    rows = [audit(r, options) for r, options in zip(records, frozen, strict=True)]
    summary = {p: totals(rows, p) for p in POLICIES}
    for field in ('methods', 'total_mac', 'inference_mac'):
        if summary['true'][field] != summary['displaced'][field]:
            raise RuntimeError('unmatched cost')
    paired = {}
    for p in POLICIES[1:]:
        pairs = [(r['routes']['true'], r['routes'][p]) for r in rows]
        paired[p] = {'different': sum(a['attempt']['method'] != b['attempt']['method'] for a, b in pairs),
                     'win': sum(a['accepted'] > b['accepted'] for a, b in pairs),
                     'loss': sum(a['accepted'] < b['accepted'] for a, b in pairs)}
    return {'n': len(rows), 'known': sum(r.known for r in records), 'pair_vs_true': paired,
            'updates_per_route_mac': len(rows) * 2 * TRAIN_MAC, 'summary': summary, 'trace': rows}


if __name__ == '__main__':
    print(render(benchmark()))
