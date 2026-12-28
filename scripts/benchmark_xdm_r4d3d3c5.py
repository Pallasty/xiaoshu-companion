"""C5 three independent lessons per strategy and seed, with no production dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3c4 import score
from scripts.xdm_consolidation import judge
from scripts.xdm_growth import Branch, Mode, Parent, Replay
from scripts.xdm_lifecycle import Curriculum
from scripts.xdm_parent import Pool
from scripts.xdm_residual import TRAIN_MAC, Network, Strategy, learn
from scripts.xdm_revision import SIZES, Census, direct

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c5'
PIN = '4fd3c3e7b2786a5ad6c8efb55f688d936dbaf6f2e0408d4e139209dcbc17b896'
Report = dict[str, Any]
SEEDS = (41, 42, 43)
STRATEGIES = tuple(Strategy)


def rebuild(seed: int) -> Network:
    parent = Parent.seal(Curriculum(active_only=True).baseline())
    for width in (4, 5):
        t = Branch(parent, Pool.make(width), Mode.FULL, Replay.UNIFORM, seed)
        t.run_to()
        if not t.decide()[2]:
            raise ValueError('C4 prerequisite failed')
        parent = t.selected
    inherited = Network.inherit(parent.net)
    old = Census.make(0, 'fit')
    if not np.array_equal(inherited.logits(old.x).argmax(axis=1), old.y):
        raise ValueError('incomplete inherited actions')
    return inherited


def measure(parent: Network, candidate: Network, test: Census) -> Report:
    old = parent.logits(test.x).argmax(axis=1)
    new = candidate.logits(test.x).argmax(axis=1)
    cuts = (0, *SIZES[:test.lesson + 1])
    matrix = [int((new[a:b] == test.y[a:b]).sum()) for a, b in zip(cuts, cuts[1:])]
    return {**score(test.y, old, new), 'correct_by_first_lesson': matrix}


def benchmark(timing: list[Report] | None = None) -> Report:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol changed')
    sets = [(Census.make(i, 'fit'), Census.make(i, 'cal'), Census.make(i, 'test')) for i in range(1, 4)]
    census = [{'lesson': fit.lesson, 'fit': len(fit.y), 'cal': len(cal.y), 'test': len(test.y),
               'cal_unordered_ceiling': cal.unordered_ceiling, 'test_unordered_ceiling': test.unordered_ceiling,
               'cal_rule': int((direct(cal.x) == cal.y).sum()), 'test_rule': int((direct(test.x) == test.y).sum()),
               'fresh_reads': int((fit.y[SIZES[fit.lesson - 1]:] < 2).sum())} for fit, cal, test in sets]
    runs = []
    for seed in SEEDS:
        base = rebuild(seed)
        for strategy in STRATEGIES:
            parent = stable = base
            for fit, cal, test in sets:
                key = {'lesson': fit.lesson, 'seed': seed, 'strategy': strategy.value}
                wall, cpu = perf_counter_ns(), process_time_ns()
                growth = learn(parent, fit, strategy, seed)
                if timing is not None:
                    timing.append({**key, 'cpu_ns': process_time_ns() - cpu, 'wall_ns': perf_counter_ns() - wall})
                verdict = judge(parent, growth, cal)
                candidate = growth.candidate
                published = parent is stable and verdict.passed
                if published:
                    stable = candidate
                runs.append({**key, 'cal_parent': verdict.before, 'cal_candidate': verdict.after,
                             'passed': verdict.passed, 'published': published, 'stable_lesson': stable.lesson,
                             'initial_error': growth.initial_error, 'trainable': growth.trainable,
                             'units': [len(b.b) for b in candidate.blocks], 'cache_mac': growth.cache_mac,
                             'prune_mac': growth.prune_mac, 'inference_mac': candidate.mac_per_example,
                             'fit_correct': int((candidate.logits(fit.x).argmax(axis=1) == fit.y).sum()),
                             'candidate': measure(parent, candidate, test), 'stable': measure(base, stable, test)})
                parent = candidate  # exploratory descendants may never bypass a failed ancestor
    return {'protocol': PIN, 'update_mac': TRAIN_MAC, 'census': census, 'runs': runs}


def render(report: Report) -> str:
    lines = ',\n'.join('    ' + json.dumps(r, sort_keys=True, allow_nan=False) for r in report['runs'])
    metadata = {k: v for k, v in report.items() if k != 'runs'}
    return json.dumps(metadata, indent=2, sort_keys=True)[:-2] + ',\n  "runs": [\n' + lines + '\n  ]\n}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', type=Path)
    args = parser.parse_args()
    samples: list[Report] = []
    print(render(benchmark(samples)))
    if args.timing:
        args.timing.write_text('[\n' + ',\n'.join(json.dumps(s) for s in samples) + '\n]\n')
