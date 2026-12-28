"""Post-hoc C5 diagnostic: can a common hidden offset reverse two read targets?"""

from __future__ import annotations

import hashlib

import numpy as np

from scripts.benchmark_xdm_r4d3d3c5 import ROOT, Report, measure, rebuild, render
from scripts.xdm_consolidation import judge
from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_parent import VOCAB, rule
from scripts.xdm_residual import Network, Strategy, learn
from scripts.xdm_revision import Census, encode, oracle, representatives
from scripts.xdm_tool_loop import LIMIT

PIN = '97951177391f151256ac68874df4cf40994583110656492724756a0cb089b0a9'


def reversal(split: str) -> Census:
    if split not in ('fit', 'cal', 'test'):
        raise ValueError('invalid split')
    rows = []
    for flip in ('', 'F'):
        for core in representatives(0):
            if split == 'test':
                rows.append(('SFHWC' + core[::-1] + 'Ff' + flip).ljust(LIMIT, 'N'))
            elif split == 'cal':
                rows.extend(core + flip + 'N' + c for c in VOCAB + 'Ff')
            else:
                rows.append(core + flip)
    x, y = [], []
    for stream in rows:
        base = stream.replace('F', '').replace('f', '')
        _, target = oracle(base)
        active = stream.rfind('F') > max(stream.rfind('C'), stream.rfind('f'))
        y.append(1 - target if active and target < 2 else target)
        latch = 0
        for c in stream:
            if c in 'FfC':
                latch = int(c == 'F')
        x.append((*encode(base, 0)[:5], latch, 0, 0))
    return Census(1, split, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64), len(y))


def control(x: Array) -> Labels:
    facts = x[:, :5].copy()
    facts[x[:, 5] == 1, :2] = facts[x[:, 5] == 1, 1::-1]
    return rule(facts)


def bound(parent: Network) -> tuple[int, float]:
    """Upper bound on the smaller reversed read margin for any common offset."""
    if parent.lesson != 0 or len(parent.blocks) != 1:
        raise ValueError('expected a C4 core')
    core = parent.blocks[0]
    d = core.w[0] - core.w[1]
    v = core.v[:, 0] - core.v[:, 1]
    opposite = d * v < 0
    upper = np.sum(np.abs(v[opposite]) * np.tanh(np.abs(d[opposite]) / 2))
    return int(opposite.sum()), float(upper)


def read_margin(net: Network) -> float:
    pair = np.eye(8)[:2]
    pair[:, 5] = 1
    scores = net.logits(pair)
    return float(min(scores[0, 1] - scores[0, 0], scores[1, 0] - scores[1, 1]))


def diagnostic() -> Report:
    if hashlib.sha256((ROOT / 'REVERSAL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('reversal protocol changed')
    fit, cal, test = (reversal(split) for split in ('fit', 'cal', 'test'))
    runs = []
    for seed in (41, 42, 43):
        parent = rebuild(seed)
        opposite, upper = bound(parent)
        for strategy in Strategy:
            growth = learn(parent, fit, strategy, seed)
            verdict = judge(parent, growth, cal)
            net = growth.candidate
            runs.append({'seed': seed, 'strategy': strategy.value, 'opposite': opposite,
                         'row_bound': round(upper, 9), 'margin': round(read_margin(net), 9),
                         'cal_before': verdict.before, 'cal_after': verdict.after, 'passed': verdict.passed,
                         'units': [len(b.b) for b in net.blocks], 'candidate': measure(parent, net, test)})
    return {'protocol': PIN, 'cal': len(cal.y), 'cal_rule': int((control(cal.x) == cal.y).sum()),
            'test': len(test.y), 'test_rule': int((control(test.x) == test.y).sum()), 'runs': runs}


if __name__ == '__main__':
    print(render(diagnostic()))
