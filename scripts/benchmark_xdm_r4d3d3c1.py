"""Bounded exploratory rewiring and pair proposal controls; no runtime integration."""

from __future__ import annotations

import hashlib
import json
import random
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from scripts.benchmark_xdm_r4d3d3a import score
from scripts.benchmark_xdm_r4d3d3b import labels, sequences
from scripts.benchmark_xdm_r4d3d3b2 import State, step, table
from scripts.xdm_decisionnet import ACTIONS, Labels
from scripts.xdm_loop_search import BANK, acceptable, propose
from scripts.xdm_pair_explorer import FitPool, Proposal, validate
from scripts.xdm_tool_loop import decode

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c1'
PIN = 'af105e3c97ca0934f8a5753b4d6524ef88d8a3057a96feaadf947f34d4a00986'
CONTROL_PIN = 'f027df66164d50a16c6850d558948b9937611f524b3a11eb1eefedf745cf9484'
ZERO = (0, 0, 0)
COLUMNS = tuple(product((-1, 0, 1), repeat=3))
LETTERS = 'SHWNU'
SEEDS = range(43051, 43083)
PAIR_BUDGET = 6


def predict(streams: list[str], column: State) -> Labels:
    weights = table(column)
    results = []
    for seq in streams:
        code = ZERO
        for event in seq:
            code = step(code, weights[event])
        results.append(ACTIONS.index(decode(np.array(code))))
    return np.array(results)


def explore_columns(fit: list[str], y: Labels, *, tolerate: bool,
                    branch: State | None = None) -> tuple[State, int]:
    """Greedy strict ascent vs one generation of temporary regressions, depth two."""
    counts = {ZERO: int((predict(fit, ZERO) == y).sum())}
    frontier = [ZERO]
    best = ZERO
    for depth in range(2):
        children = sorted({node[:i] + (v,) + node[i + 1:] for node in frontier
                           for i, weight in enumerate(node) if weight == 0 for v in (-1, 1)})
        for col in children:
            counts[col] = int((predict(fit, col) == y).sum())
        winner = max(children, key=counts.__getitem__)
        if counts[winner] > counts[best]:
            best = winner
        elif not tolerate:
            break
        if depth == 0 and branch is not None:
            if not tolerate or branch not in children:
                raise ValueError('diagnostic branch must be a single edit')
            frontier = [branch]
        else:
            frontier = children if tolerate else [best]
    return best, len(counts) - 1


def rewiring() -> dict:
    fit = sequences(1, 2, 3)
    y = labels(fit)
    proposals = {name: explore_columns(fit, y, tolerate=mode) for name, mode in
                 [('strict', False), ('one_round_grace', True)]}
    proposals['exhaustive'] = (max(COLUMNS, key=lambda c: int((predict(fit, c) == y).sum())), 26)
    singles = [c for c in COLUMNS if sum(map(bool, c)) == 1]
    diagnostic = []
    for branch in singles:
        col, used = explore_columns(fit, y, tolerate=True, branch=branch)
        diagnostic.append({'first': list(branch), 'best': list(col), 'budget_used': used})
    cal = sequences(4)
    truth = labels(cal)
    old = predict(cal, ZERO)
    legacy = np.array(['U' not in s for s in cal])
    decisions = {}
    for col in sorted({ZERO, *singles, *(c for c, _ in proposals.values())}):
        new = predict(cal, col)
        decisions[col] = {'column': list(col), 'fit': int((predict(fit, col) == y).sum()),
                          'cal': int((new == truth).sum()), 'forgotten': int(((old == truth) & (new != truth)).sum()),
                          'admit': acceptable(old, new, truth, legacy)}
    selected = {k: col if decisions[col]['admit'] else ZERO for k, (col, _) in proposals.items()}
    test = sequences(5)
    gold = labels(test)
    for col, row in decisions.items():
        pred = predict(test, col)
        row['test'] = int((pred == gold).sum())
        row['wrong_read'] = score(pred, gold)['wrong_read']
    return {'post_hoc': diagnostic, 'columns': list(decisions.values()), 'methods': {
        k: {'proposal': list(col), 'budget_used': cost, 'retained': list(selected[k]),
            'test': decisions[selected[k]]['test']} for k, (col, cost) in proposals.items()}}


def settings() -> list[str]:
    """ABCD encodes two ordered comparisons; the fifth letter is irrelevant."""
    return [a + x + ''.join(c for c in rest if c != x)
            for a, *rest in combinations(LETTERS, 4) for x in rest]


def relation(key: str, streams: list[str]) -> Labels:
    a, b, c, d = key
    return np.array([int((s.rindex(a) < s.rindex(b)) == (s.rindex(c) < s.rindex(d))) for s in streams])


def partitions(key: str, *, shortcut: bool = False) -> tuple[list[str], list[str]]:
    """In the diagnostic FIT only, the distractor always immediately precedes the third letter."""
    decoy, = set(LETTERS) - set(key)
    fit, cal = [], []
    for letters in permutations(LETTERS):
        s = ''.join(letters)
        if set(s.replace(decoy, '')[:2]) == set(key[:2]):
            if not shortcut or decoy + key[2] in s:
                fit.append(s)
        else:
            cal.append(s)
    return fit, cal


def stress() -> list[str]:
    return [(s * 13)[:n - 5] + s for n in (8, 16, 32, 64)
            for s in map(''.join, permutations(LETTERS))]


def measure(pool: FitPool, chosen: Proposal) -> dict:
    """Compare FIT ceilings only; do not train or pick a lucky random candidate."""
    all_pairs = list(combinations(range(len(BANK)), 2))
    varying = list(combinations(pool.ranked, 2))
    oracle = pool.compare(all_pairs)
    balanced = pool.propose(diverse=False)

    def random_hits(pairs: list[tuple[int, int]]) -> int:
        return sum(pool.compare(random.Random(seed).sample(pairs, PAIR_BUDGET)).perfect > 0 for seed in SEEDS)

    return {'base': pool.base, 'single': pool.single, 'exhaustive_pairs': oracle.evaluations,
            'exhaustive_perfect': oracle.perfect, 'random_hits': random_hits(all_pairs),
            'varying_hits': random_hits(varying), 'varying_pairs': len(varying),
            'balance_budget': balanced.evaluations, 'balance': balanced.ceiling,
            'diverse_budget': chosen.evaluations, 'diverse': chosen.ceiling}


def trial(key: str, *, shortcut: bool = False) -> dict:
    fit, cal = partitions(key, shortcut=shortcut)
    y = relation(key, fit)
    pool = FitPool(fit, y)
    chosen = pool.propose()
    result = {'key': key, 'fit_n': len(fit), 'cal_n': len(cal),
              'old_proposed': bool(propose(fit, y)), 'fit': measure(pool, chosen),
              'rows': [[b.trigger, b.reset] for b in chosen.layout]}
    run = validate(fit, y, chosen.layout, cal, relation(key, cal))
    if run.candidate is not None:
        result['trial_fit'] = int((run.candidate.predict(fit) == y).sum())
    test = stress()
    truth = relation(key, test)
    result.update(base_cal=run.baseline_correct, trial_cal=run.candidate_correct,
                  accepted=run.selected is not run.baseline, test_n=len(test),
                  trial_test=int((run.candidate.predict(test) == truth).sum()) if run.candidate else None,
                  retained_test=int((run.selected.predict(test) == truth).sum()))
    return result


def benchmark() -> dict:
    for name, digest in [('PROTOCOL.md', PIN), ('CONTROL.md', CONTROL_PIN)]:
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('protocol drift: ' + name)
    tiny = ['SHNU', 'SHUN', 'HSNU', 'HSUN']
    pool = FitPool(tiny, relation('SHNU', tiny))
    reference = pool.compare(list(combinations(range(len(BANK)), 2)))
    return {'rewire': rewiring(), 'tiny': {'base': pool.base, 'single': pool.single,
            'perfect_pairs': reference.perfect, 'pairs': reference.evaluations},
            'seeds': len(SEEDS), 'orders': [trial(key) for key in settings()],
            'shortcut': trial('SHNU', shortcut=True)}


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2, sort_keys=True))
