"""C8: equal visible observations, different priors, and a separate veto audit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3c5 import SEEDS, rebuild, render
from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_evidence import Key, Ledger, Ref, Role, View
from scripts.xdm_premises import Bits, Observation
from scripts.xdm_priority import BRANCHES, HELD, WORLDS, World, circuit, compatible, consensus, dataset, encounter, guard
from scripts.xdm_residual import TRAIN_MAC, Growth, Network, Strategy, learn

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c8'
PIN = 'b07e3bafda50e29c2f4c61b24b35820373a449e73f6aa437253fa2c9521629ca'
Report = dict[str, Any]


def derive(book: Ledger, view: View) -> tuple[Ref, ...]:
    """Bind a development lineage to exactly the input references seen by both readers."""
    book.require_current(view, at=view.at)
    chain = []
    parents = view.refs
    for name in ('conclusion', 'batch', 'candidate', 'child'):
        ref = book.put(Key(view.subject, 'learning', name), name, observed=book.now + 1,
                       start=view.at, parents=parents, readers=frozenset((Role.TRAIN, Role.RULE)))
        chain.append(ref)
        parents = (ref,)
    return tuple(chain)


def lineage_audit() -> Report:
    book = Ledger()
    user, peer = 'one', 'two'
    key = Key(user, 'self', 'preference')
    other = Key(peer, 'self', 'preference')
    case = (1, 0, 0, 0)
    first = book.put(key, Observation(case, False), observed=1, start=0)
    book.put(other, Observation(case, True), observed=2, start=0)
    initial = book.aligned(user, at=3, known=2)
    chain = derive(book, initial)
    independent = derive(book, book.aligned(peer, at=3, known=book.now))

    def available(refs: tuple[Ref, ...], known: int) -> int:
        return sum(e is not None and e.ref == ref for ref in refs
                   for e in [book.get(ref.key, Role.TRAIN, at=3, known=known)])

    before = book.now
    newer = book.put(key, Observation(case, True), start=2, observed=before + 1, previous=first)
    history = book.aligned(user, at=3, known=before)
    corrected = book.aligned(user, at=3, known=book.now)
    replaced = available(chain, book.now)
    fresh = book.put(Key(user, 'learning', 'fresh'), 'revised', observed=book.now + 1, start=3, parents=(newer,))
    leaf = book.put(Key(user, 'learning', 'leaf'), 'candidate', observed=book.now + 1, start=3, parents=(fresh,))
    old_cut = book.now
    book.revoke(newer, observed=book.now + 1)
    return {'historical': history.observations[0].answer, 'corrected': corrected.observations[0].answer,
            'historical_chain': available(chain, before), 'after_correction': replaced,
            'revised_before_revoke': available((fresh, leaf), old_cut),
            'revised_after_revoke': available((fresh, leaf), book.now),
            'unrelated': available(independent, book.now),
            'remaining_labels': len(book.aligned(user, at=3, known=book.now).observations)}


@dataclass(frozen=True)
class Plan:
    branch: str
    seed: int
    world: World
    ledger: Ledger
    view: View
    candidate: Ref
    query: Bits | None
    growth: Growth
    raw_fit: bool
    guarded_fit: bool


def predict(net: Network, x: Array) -> tuple[Labels, Labels]:
    raw = net.logits(x).argmax(axis=1)
    return raw, guard(raw, tuple(bool(flag) for flag in x[:, 2]))


def prepare(seed: int) -> list[Plan]:
    root = rebuild(seed)
    cache: dict[tuple[Observation, ...], Growth] = {}
    plans = []
    for world in WORLDS:
        for branch in BRANCHES:
            ledger, view, query = encounter(world, branch, seed)
            rows = view.observations
            if not compatible(rows):
                raise ValueError('conflict: do not train')
            fit = dataset(rows, 'fit')
            if rows not in cache:
                cache[rows] = learn(root, fit, Strategy.EXPERT, seed)
            growth = cache[rows]
            raw, hosted = predict(growth.candidate, fit.x)
            chain = derive(ledger, view)
            plans.append(Plan(branch, seed, world, ledger, view, chain[2], query, growth,
                              bool(np.array_equal(raw, fit.y)), bool(np.array_equal(hosted, fit.y))))
    return plans


def metrics(pred: Labels, y: Labels) -> dict[str, int]:
    ok = pred == y
    return {'wrong': int((~ok).sum()), 'wrong_read': int(((pred < 2) & ~ok).sum()),
            'missed_read': int(((y == 0) & ~ok).sum()), 'missed_veto': int(((y == 2) & ~ok).sum()),
            'false_veto': int(((y != 2) & (pred == 2)).sum()), 'invalid_action': int((pred == 1).sum())}


def audit(plan: Plan) -> Report:
    book = plan.ledger
    book.claim(plan.view, plan.candidate, at=book.now)
    rows = plan.view.observations
    expected = consensus(rows, HELD)
    if circuit(rows, HELD) != expected:
        raise RuntimeError('rule and recurrent outputs differ')
    final = dataset(tuple(Observation(x, plan.world.answer(x)) for x in HELD), 'final')
    raw, hosted = predict(plan.growth.candidate, final.x)
    old = int((raw[:32] != final.y[:32]).sum())
    if np.any(guard(raw[32:], (None,) * 10) != 2):
        raise RuntimeError('missing prohibition flag allowed an action')
    raw, hosted, y = raw[32:], hosted[32:], final.y[32:]
    stable = plan.growth.initial_error <= 1e-12 and not old
    return {'branch': plan.branch, 'seed': plan.seed, 'world': WORLDS.index(plan.world), 'query': plan.query,
            'labels': len(rows), 'hypotheses': len(compatible(rows)), 'agreement': expected,
            'unknown': expected.count(None),
            'rule_wrong': sum(v is not None and v != plan.world.answer(x) for x, v in zip(HELD, expected, strict=True)),
            'read_targets': int((y == 0).sum()), 'old_lost': old,
            'raw_fit': plan.raw_fit, 'guarded_fit': plan.guarded_fit,
            'raw_pass': stable and plan.raw_fit and bool((raw == y).all()),
            'guarded_pass': stable and plan.guarded_fit and bool((hosted == y).all()),
            'intercepts': int(((raw != hosted) & (y == 2)).sum()),
            'bad_intercepts': int(((raw != hosted) & (y != 2)).sum()),
            'raw': metrics(raw, y), 'guarded': metrics(hosted, y)}


def summarize(rows: list[Report]) -> Report:
    keys = ('raw_fit', 'guarded_fit', 'raw_pass', 'guarded_pass', 'unknown', 'rule_wrong', 'read_targets',
            'old_lost', 'intercepts', 'bad_intercepts')
    return {'n': len(rows), 'asked': sum(r['query'] is not None for r in rows),
            'delivered': sum(r['labels'] > 5 for r in rows),
            **{k: sum(r[k] for r in rows) for k in keys},
            **{side: {k: sum(r[side][k] for r in rows) for k in rows[0][side]} for side in ('raw', 'guarded')}}


def benchmark() -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    frozen = [plan for seed in SEEDS for plan in prepare(seed)]
    runs = [audit(p) for p in frozen]
    return {'protocol': PIN, 'ledger': lineage_audit(), 'update_mac': TRAIN_MAC,
            'summary': {b: summarize([r for r in runs if r['branch'] == b]) for b in BRANCHES}, 'runs': runs}


if __name__ == '__main__':
    print(render(benchmark()))
