"""Isolated replay of the public C5 → C6 curriculum; no model publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3a import score
from scripts.benchmark_xdm_r4d3d3b import labels, long_cases, sequences
from scripts.xdm_checkpoint import save
from scripts.xdm_decisionnet import DecisionNet, Labels
from scripts.xdm_lifecycle import BATCH, BUDGET, LAYOUT, Curriculum, Strategy, Trial, expand
from scripts.xdm_loop_search import states

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c3'
PIN = '625111588c57aeec30664af25276469b1052e1f2f7e134d8a6eb2ab2ae0c3712'
CONTROL_PIN = '612f6d5635f352078f81cccfb5806af2050652df3e8239da08b73060d93d8947'
SEEDS = (41, 42, 43)


def expansion_error(parent: DecisionNet) -> float:
    """Check both output heads on all combinations including the new input bit."""
    x = np.array(list(product((0., 1.), repeat=4)))
    before, after = parent.predict(x[:, :3]), expand(parent).predict(x)
    error = max(float(np.abs(a - b).max()) for a, b in zip(before, after, strict=True))
    if error > 1e-12:
        raise AssertionError('silent expansion changed predictions')
    return error


def check_restart(trial: Trial) -> bool:
    """Finish from a queued request in a fresh interpreter and compare full terminal states."""
    with TemporaryDirectory() as tmp:
        source, end = Path(tmp) / 'pending.json', Path(tmp) / 'end.json'
        trial.run_to(237)
        trial.request()
        save(source, trial)
        cmd = [sys.executable, '-B', '-m', 'scripts.xdm_checkpoint', str(source), str(end)]
        if trial.data.active_only:
            cmd.append('--active-only')
        subprocess.run(cmd, check=True, timeout=30, cwd=ROOT.parents[1])
        trial.run_to(BUDGET)
        trial.decide()
        if trial.snapshot() != end.read_bytes():
            raise AssertionError('resume changed terminal state')
    return True


class Evaluation:
    """Shared frozen TEST features; no access from training or promotion."""

    def __init__(self, base: DecisionNet) -> None:
        cases = sequences(5)
        self.x = states(cases, LAYOUT)
        self.y = labels(cases)
        self.legacy = np.array(['U' not in s for s in cases])
        self.old = base.predict(self.x[:, :3])[0].argmax(axis=1)
        long = long_cases()
        self.long_x, self.long_y = states(long, LAYOUT), labels(long)

    def measure(self, model: DecisionNet) -> dict[str, int]:
        inputs = len(model.w)
        pred: Labels = model.predict(self.x[:, :inputs])[0].argmax(axis=1)
        long = model.predict(self.long_x[:, :inputs])[0].argmax(axis=1)
        correct = pred == self.y
        metrics = score(pred, self.y)
        return {'correct': int(correct.sum()), 'legacy': int(correct[self.legacy].sum()),
                'new': int(correct[~self.legacy].sum()), 'forgotten': int(((self.old == self.y) & ~correct).sum()),
                'wrong_read': metrics['wrong_read'], 'missed_reject': metrics['missed_reject'],
                'long': int((long == self.long_y).sum())}


def benchmark(*, active_only: bool = False) -> dict[str, Any]:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol drift')
    if active_only and hashlib.sha256((ROOT / 'CONTROL.md').read_bytes()).hexdigest() != CONTROL_PIN:
        raise ValueError('control protocol drift')
    data = Curriculum(active_only=active_only)
    parent = data.baseline()
    error = expansion_error(parent)
    frozen = []
    for method, seed in product(Strategy, SEEDS):
        trial = Trial(data, parent, method, seed)
        trial.run_to(BUDGET)
        before, after = trial.decide()
        frozen.append((trial, before, after))
    resumed = check_restart(Trial(data, parent, Strategy.PRIORITY, 41))
    test = Evaluation(parent)
    results = []
    for trial, before, after in frozen:
        results.append({'strategy': trial.strategy.value, 'seed': trial.seed, 'phase': trial.phase.value,
                        'cal_base': before, 'cal_candidate': after, 'candidate': test.measure(trial.candidate),
                        'selected': test.measure(trial.selected)})
    return {'updates': BUDGET, 'batch': BATCH, 'fit_old': data.cut, 'fit_new': len(data.y) - data.cut,
            'max_expansion_error': error, 'restart_identical': resumed, 'baseline': test.measure(parent),
            'test_old': int(test.legacy.sum()), 'test_new': int((~test.legacy).sum()),
            'long_n': len(test.long_y), 'runs': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active-only', action='store_true')
    print(json.dumps(benchmark(active_only=parser.parse_args().active_only), indent=2, sort_keys=True))
