"""Reproducible C4 campaign. Optional timings go to a separate file."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from typing import Any

import numpy as np

from scripts.xdm_decisionnet import ACTIONS, DecisionNet, Labels
from scripts.xdm_growth import Branch, Mode, Parent, Replay
from scripts.xdm_lifecycle import BATCH, BUDGET, Curriculum
from scripts.xdm_parent import BITS, VOCAB, Pool, WorkingMemory, actions, binary, calibrate, grow, rule
from scripts.xdm_topology import magnitude, prune, search_mask

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3c4'
PINS = {'PROTOCOL.md': '788048794c355433c5415205a06bd1b34abc6c54cedd7a455b9b66984f1fd4dc',
        'TOPOLOGY.md': 'a223fe99a6f54f7deb272ba55cde43449e6861222158d996945902b1a009c991'}
GROUPS = [(m, r) for m in (Mode.FULL, Mode.ROW) for r in Replay] + [(Mode.SCRATCH, Replay.UNIFORM)]
Report = dict[str, Any]


def oracle(active: set[str]) -> int:
    if 'W' in active:
        return ACTIONS.index('reject')
    if active == {'S'}:
        return ACTIONS.index('stock')
    if active == {'H'}:
        return ACTIONS.index('history')
    return ACTIONS.index('abstain')


def transitions() -> dict[str, int]:
    """Verify both slots after each event against set mutation, independent of DELTA."""
    prefixes = [''.join(c for c, bit in zip(BITS, row, strict=True) if bit) for row in binary(5)]
    observed, truth, expected = [], [], []
    for left, right, source, event in product(prefixes, prefixes, range(2), VOCAB):
        memory = WorkingMemory()
        memory.feed(0, left or 'N')
        memory.feed(1, right or 'N')
        memory.feed(source, event)
        slots = [set(left), set(right)]
        if event == 'C':
            slots[source].clear()
        elif event.islower():
            slots[source].discard(event.upper())
        elif event != 'N':
            slots[source].add(event)
        observed.extend(memory.facts)
        for slot in slots:
            truth.append(oracle(slot))
            expected.append([b in slot for b in BITS])
    facts = np.asarray(observed)
    return {'transitions': len(truth) // 2, 'slot_checks': len(truth),
            'wrong_facts': int(np.any(facts != expected, axis=1).sum()),
            'wrong_rules': int((rule(facts) != truth).sum())}


def expansion_error(net: DecisionNet) -> float:
    x = binary(len(net.w) + 1)
    return max(float(np.abs(a - b).max()) for a, b in zip(net.predict(x[:, :-1]),
                                                          grow(net).predict(x), strict=True))


def score(y: Labels, old: Labels, new: Labels) -> dict[str, int]:
    ok, was = new == y, old == y
    return {'n': len(y), 'correct': int(ok.sum()), 'gained': int((ok & ~was).sum()),
            'forgotten': int((~ok & was).sum()), 'read_targets': int((y < 2).sum()),
            'correct_reads': int((ok & (new < 2)).sum()), 'misreads': int((~ok & (new < 2)).sum()),
            'missed_reject': int((~ok & (y == ACTIONS.index('reject'))).sum())}


class Evaluation:
    def __init__(self, width: int) -> None:
        self.test = Pool.make(width, 5)
        self.all = binary(width)
        self.gold = rule(np.pad(self.all, ((0, 0), (0, 5 - width))))
        self.groups = {'C5': slice(0, 5**5), 'U': slice(5**5, 6**5)}
        if width == 5:
            self.groups['P'] = slice(6**5, 7**5)

    def measure(self, old: Labels, net: DecisionNet) -> Report:
        y = self.test.y
        new = actions(net, self.test.x)
        return {**score(y, old, new), 'state_errors': int((actions(net, self.all) != self.gold).sum()),
                'by_group': {k: score(y[s], old[s], new[s]) for k, s in self.groups.items()}}

    def topology(self, trial: Branch, old: Labels) -> Report:
        mask = search_mask(trial.candidate, trial.pool)
        same_size = magnitude(trial.candidate, mask.bit_count())
        result: Report = {'edges': mask.bit_count()}
        for name, bits in [('fit', mask), ('magnitude', same_size)]:
            net = prune(trial.candidate, bits)
            cal = calibrate(trial.parent.net, net)
            fit_error = int((actions(net, trial.pool.x) != trial.pool.y).sum())
            result[name] = {'mask': bits, 'fit_error': fit_error, 'cal': cal[1], 'pass': cal[2],
                            'candidate': self.measure(old, net)}
        return result


def campaign(width: int, parents: dict[int, Parent], timing: list[Report]) -> tuple[Report, dict[int, Parent]]:
    fit, evaluation = Pool.make(width), Evaluation(width)
    test = evaluation.test
    direct = rule(np.pad(test.x, ((0, 0), (0, 5 - width))))
    successors: dict[int, Parent] = {}
    runs, sparse = [], []
    for seed, parent in parents.items():
        error = expansion_error(parent.net)
        if error > 1e-12:
            raise RuntimeError('expansion changed predictions')
        old = actions(parent.net, test.x)
        baseline = evaluation.measure(old, parent.net)
        for mode, replay in GROUPS:
            key = {'seed': seed, 'mode': mode.value, 'replay': replay.value}
            wall, cpu = perf_counter_ns(), process_time_ns()
            t = Branch(parent, fit, mode, replay, seed)
            t.run_to()
            timing.append({'width': width, **key, 'cpu_ns': process_time_ns() - cpu,
                           'wall_ns': perf_counter_ns() - wall})
            before, after, passed = t.decide()
            grown = grow(parent.net) if mode != Mode.SCRATCH else DecisionNet.initialize(width)
            changed = sum(int((a != b).sum()) for a, b in zip(grown.parameters, t.candidate.parameters,
                                                                strict=True))
            runs.append({**key, 'expansion_error': error, 'cal_parent': before, 'cal_candidate': after,
                         'pass': passed, 'train_rows': BATCH * BUDGET, 'fresh_rows': t.fresh * BUDGET,
                         'extra_forward_rows': fit.cut * (BUDGET + 1) if t.anchor is not None else 0,
                         'gradient_scalars_per_step': sum(w.size for w in t.optimizer.first),
                         'changed_vs_init': changed, 'parent': baseline,
                         'candidate': evaluation.measure(old, t.candidate),
                         'selected': evaluation.measure(old, t.selected.net)})
            if mode == Mode.FULL and replay == Replay.UNIFORM and passed:
                successors[seed] = t.selected
            if mode == Mode.ROW and replay == Replay.NONE:
                sparse.append({'seed': seed, **evaluation.topology(t, old)})
    return {'old_fit': fit.cut, 'new_fit': len(fit.y) - fit.cut, 'cal_n': (width + 2)**4,
            'rule': score(test.y, direct, direct), 'runs': runs, 'topology': sparse}, successors


def benchmark(timing: list[Report] | None = None) -> Report:
    for name, pin in PINS.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f'protocol changed: {name}')
    logs = [] if timing is None else timing
    base = Parent.seal(Curriculum(active_only=True).baseline())
    t1, advanced = campaign(4, dict.fromkeys((41, 42, 43), base), logs)
    t2, _ = campaign(5, advanced, logs)
    return {'sha256': PINS, 'T1': t1, 'T2': t2, 'two_sources': transitions()}


def render(report: Report) -> str:
    """One JSON record per line for diffing repeated trials."""
    def encode(value: Any) -> str:
        return json.dumps(value, sort_keys=True, allow_nan=False)

    lines = []
    for key, val in report.items():
        if key in ('T1', 'T2'):
            fields = []
            for k, v in val.items():
                if isinstance(v, list):
                    text = '[\n' + ',\n'.join('      ' + encode(row) for row in v) + '\n    ]'
                else:
                    text = encode(v)
                fields.append(f'    "{k}": {text}')
            lines.append(f'  "{key}": {{\n' + ',\n'.join(fields) + '\n  }')
        else:
            lines.append(f'  "{key}": {encode(val)}')
    return '{\n' + ',\n'.join(lines) + '\n}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', type=Path)
    args = parser.parse_args()
    measurements: list[Report] = []
    print(render(benchmark(measurements)))
    if args.timing:
        args.timing.write_text('[\n' + ',\n'.join(json.dumps(r) for r in measurements) + '\n]\n')
