"""C2: identical-tail recall, proxy disambiguation and slot reuse on synthetic data."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path

import numpy as np

from scripts.benchmark_xdm_r4d3d3a import collisions
from scripts.benchmark_xdm_r4d3d3c1 import LETTERS, partitions, relation
from scripts.xdm_binding import Fact, Key, Ledger, Ref
from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_fit_intervention import rank_probes, select_probes
from scripts.xdm_loop_search import Bit, states
from scripts.xdm_pair_explorer import FitPool, Trial, validate

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c2'
PIN = '1ea71e086de71d204ae04d1759da1007f7ecc45b97a48d6bd5e31518bcb59009'
CONTROL_PIN = '7ff0b60501618ac66413ba40bd786019839e1d2758446ae349dd311a668d466f'
KEY = 'SHNU'
LENGTHS = (8, 16, 32, 59)


def tails(length: int) -> list[str]:
    return ['C' * length, 'W' * (length - 1) + 'C',
            ''.join('WC'[i % 2] for i in range(length - 1)) + 'C',
            ''.join('W' if i % 5 == 2 else 'C' for i in range(length - 1)) + 'C']


def challenge() -> list[str]:
    return [''.join(p) + tail for n in LENGTHS for tail in tails(n) for p in permutations(LETTERS)]


def training_arms() -> tuple[dict[str, list[str]], dict]:
    seed = [s + 'C' for s in partitions(KEY, shortcut=True)[0]]
    full = [s + 'C' for s in partitions(KEY)[0]]
    initial = FitPool(seed, relation(KEY, seed))
    probes = rank_probes(initial, initial.propose().layout, sorted(set(full) - set(seed)))
    arms = {'seed': seed, 'all': full}
    evidence = {}
    for name, maximize in [('placebo', False), ('intervene', True)]:
        chosen = select_probes(probes, 'W', maximize=maximize)
        arms[name] = seed + [p.stream for p in chosen]
        evidence[name] = {p.stream: p.disagreement for p in chosen}
    return arms, evidence


def order_scores(streams: list[str], truth: Labels, predicted: Labels) -> dict:
    """One successful pair requires two correct answers, not just different answers."""
    correct = dict(zip(streams, map(bool, truth == predicted), strict=True))
    paired = {}
    for a, b in ('SH', 'NU'):
        swap = str.maketrans(a + b, b + a)
        paired[a + b] = sum(ok and correct[s.translate(swap)] for s, ok in correct.items()
                            if s.index(a) < s.index(b))
    groups = defaultdict(list)
    for s, ok in correct.items():
        groups[(s[:5].replace('W', ''), s[5:])].append(ok)
    by_length = Counter(len(s) - 5 for s, ok in correct.items() if ok)
    return {'correct': sum(correct.values()), 'pairs': paired,
            'all_five_positions': sum(all(g) for g in groups.values()),
            'by_tail': {str(n): by_length[n] for n in LENGTHS}}


def explicit_control(train: list[str], test: list[str]) -> dict[str, Labels]:
    """Oracle features: task identity is supplied, unlike the discovered rows."""
    def bits(rows: list[str]) -> Array:
        return states(rows, (Bit('H', 'S'), Bit('U', 'N')))[:, -2:]

    x, z = bits(train), bits(test)
    y = relation(KEY, train)
    lookup = {tuple(row): int(v) for row, v in zip(x, y, strict=True)}
    out = {'dictionary': np.array([lookup[tuple(row)] for row in z]),
           'direct': (z[:, 0] == z[:, 1]).astype(int)}
    for name, joint in [('concat_ridge', False), ('joint_ridge', True)]:
        def design(q: Array) -> Array:
            features = np.column_stack((q, q.prod(axis=1))) if joint else q
            return np.column_stack((features, np.ones(len(q))))

        a = design(x)
        penalty = np.eye(a.shape[1])
        penalty[-1, -1] = 0
        w = np.linalg.solve(a.T @ a + penalty, a.T @ np.eye(2)[y])
        out[name] = (design(z) @ w).argmax(axis=1)
    return out


def recall() -> dict:
    arms, evidence = training_arms()
    cal = [s + 'CC' for s in partitions(KEY)[1]]
    runs: dict[str, Trial] = {}
    for name, fit in arms.items():
        y = relation(KEY, fit)
        proposal = FitPool(fit, y).propose()
        runs[name] = validate(fit, y, proposal.layout, cal, relation(KEY, cal))
    test = challenge()
    gold = relation(KEY, test)
    bounds = {f'last_{n}': collisions(np.array([s[-n:] for s in test]), gold)['ceiling'] for n in (1, 2, 8)}
    bounds['core'] = collisions(states(test), gold)['ceiling']
    results = {}
    for name, run in runs.items():
        candidate = run.candidate
        results[name] = {'fit_n': len(arms[name]), 'base_cal': run.baseline_correct,
                         'candidate_cal': run.candidate_correct, 'accepted': run.selected is not run.baseline,
                         'rows': [[b.trigger, b.reset] for b in candidate.layout] if candidate else [],
                         'candidate': order_scores(test, gold, candidate.predict(test)) if candidate else None,
                         'retained': order_scores(test, gold, run.selected.predict(test))}
    controls = explicit_control(arms['intervene'], test)
    return {'probes': evidence, 'cal_n': len(cal), 'test_n': len(test), 'ceilings': bounds, 'arms': results,
            'controls': {k: order_scores(test, gold, v) for k, v in controls.items()}}


# Reference dictionary uses creation time, never a physical slot or generation.
Record = tuple[Key, int, int, int, int]


def record(fact: Fact | None) -> Record | None:
    if fact is None:
        return None
    return fact.ref.key, fact.created, fact.updated, fact.ref.version, fact.value


def bindings() -> dict:
    methods = ('slot', 'key', 'generation', 'exact', 'dictionary', 'version_only', 'stale_payload')
    scores = {method: Counter(correct_role=0, correct_fact=0, stale_return=0, live_miss=0)
              for method in methods}
    totals = Counter()
    for source, item, amount, reuse, new_value in product(('A', 'B'), ('x', 'y'), (1, 2),
                                                          ('same', 'source', 'entity'), (1, 2)):
        other = 'B' if source == 'A' else 'A'
        request = Key(source, item, 'request')
        receipt = Key(other, item, 'receipt')
        replacement = {'same': request, 'source': Key(other, item, 'request'),
                       'entity': Key(source, 'y' if item == 'x' else 'x', 'request')}[reuse]
        ledger = Ledger()
        current: dict[Key, Record] = {}
        cache: dict[int, Record] = {}
        totals['scenarios'] += 1

        def query(ref: Ref, born: int, expected: Record | None) -> None:
            at_slot = ledger.snapshot()[ref.slot]
            matched = at_slot if at_slot and at_slot.ref.key == ref.key else None
            same_life = matched if matched and matched.ref.generation == ref.generation else None
            by_key = current.get(ref.key)
            if by_key and (by_key[1], by_key[3]) != (born, ref.version):
                by_key = None
            exact = ledger.read(ref)
            version_only = matched if matched and matched.ref.version == ref.version else None
            actual = (record(at_slot), record(matched), record(same_life), record(exact), by_key,
                      record(version_only), cache[exact.created] if exact else None)
            totals['queries'] += 1
            totals['stale' if expected is None else 'live'] += 1
            for method, got in zip(methods, actual, strict=True):
                counts = scores[method]
                counts['correct_role'] += (got[0].role if got else None) == (expected[0].role if expected else None)
                counts['correct_fact'] += got == expected
                counts['stale_return'] += expected is None and got is not None
                counts['live_miss'] += expected is not None and got is None

        first = ledger.create(request, amount, 1)
        bought = ledger.create(receipt, 1, 2)
        if first is None or bought is None:
            raise AssertionError('initial facts missing')
        current[request] = (request, 1, 1, 1, amount)
        current[receipt] = (receipt, 2, 2, 1, 1)
        cache[1], cache[2] = current[request], current[receipt]
        query(first, 1, current[request])
        query(bought, 2, current[receipt])
        before = ledger.snapshot()
        if (ledger.cancel(first, other, 3) or ledger.cancel(bought, other, 3)
                or ledger.revise(first, source, 1, 2) is not None or ledger.snapshot() != before):
            raise AssertionError('invalid write changed active facts')
        totals['denied'] += 3
        revised = ledger.revise(first, source, 3 - amount, 3)
        if revised is None:
            raise AssertionError('valid revision failed')
        current[request] = (request, 1, 3, 2, 3 - amount)
        query(first, 1, None)
        query(revised, 1, current[request])
        if ledger.cancel(first, source, 4) or not ledger.cancel(revised, source, 4):
            raise AssertionError('wrong cancellation target')
        totals['denied'] += 1
        del current[request]
        query(first, 1, None)
        query(revised, 1, None)
        query(bought, 2, current[receipt])
        fresh = ledger.create(replacement, new_value, 5)
        if fresh is None or fresh.slot != first.slot or fresh.generation == first.generation:
            raise AssertionError('expected slot reuse with a fresh generation')
        current[replacement] = (replacement, 5, 5, 1, new_value)
        cache[5] = current[replacement]
        before = ledger.snapshot()
        if (ledger.cancel(first, source, 6) or ledger.revise(revised, source, 2, 7) is not None
                or ledger.snapshot() != before):
            raise AssertionError('delayed message affected replacement')
        totals['denied'] += 2
        query(first, 1, None)
        query(revised, 1, None)
        query(fresh, 5, current[replacement])
        query(bought, 2, current[receipt])
        totals['receipt_preserved'] += record(ledger.read(bought)) == current[receipt]
    return {'counts': dict(totals), 'methods': {k: dict(v) for k, v in scores.items()}}


def benchmark() -> dict:
    for name, digest in [('PROTOCOL.md', PIN), ('CONTROL.md', CONTROL_PIN)]:
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('protocol drift: ' + name)
    return {'recall': recall(), 'binding': bindings()}


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2, sort_keys=True))
