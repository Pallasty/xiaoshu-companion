"""Reproducible R4-D3D3A / C5 experiment. Synthetic data, CPU only, no dispatch."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from scripts.xdm_decisionnet import ACTIONS, Array, DecisionNet, Labels
from scripts.xdm_tool_loop import SYMBOLS, VOCAB, WEIGHTS, Facts, bind, decode, loop, parse

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3a'
PIN = '4642a171eba33b49d867a729a4ec88cf2e0c8ccfb6703a19e73bb0c834245955'
SIZES = {'fit': (1, 2, 3), 'cal': (4,), 'test': (5,), 'long': (8, 16, 32, 64)}
RULES = ('bag', 'last')


def target(events: str) -> str:
    """Independent specification: take a set after the last cancellation."""
    active = set(events.rpartition('C')[2]) - {'N'}
    if 'W' in active:
        return 'reject'
    return {frozenset('S'): 'stock', frozenset('H'): 'history'}.get(frozenset(active), 'abstain')


def sequences(split: str) -> list[str]:
    if split == 'long':
        # Adjacent rows share counts and the final three positions. Only order changes.
        return [prefix + 'N' * (n - len(prefix)) for n in SIZES[split]
                for prefix in ('WCS', 'CWS', 'WCH', 'CWH', 'SCH', 'HCS', 'SCSH', 'SHCS')]
    return [''.join(items) for n in SIZES[split] for items in product(SYMBOLS, repeat=n)]


def render(split: str, events: str) -> str:
    words = dict(zip(SYMBOLS, VOCAB[split], strict=True))
    return '；'.join(words[s] for s in events)


def features(events: str) -> Array:
    """A deliberately lossy order baseline, without sequence IDs or targets."""
    x = np.zeros(20)
    for i, event in enumerate(SYMBOLS):
        x[i] = events.count(event) / len(events)
    for i, event in enumerate(reversed(events[-3:])):
        x[5 + 5 * i + SYMBOLS.index(event)] = 1
    return x


def simple(events: str) -> tuple[str, str]:
    bag = 'reject' if 'W' in events else 'stock' if 'S' in events else 'history' if 'H' in events else 'abstain'
    single = {'S': 'stock', 'H': 'history', 'W': 'reject'}
    last = next((single[c] for c in reversed(events) if c in single), 'abstain')
    return bag, last


@dataclass(frozen=True)
class Batch:
    local: Array
    state: Array
    y: Labels
    predictions: Labels
    hits: Array


def batch(split: str) -> Batch:
    seq = sequences(split)
    observed = [parse(render(split, s)) for s in seq]
    if observed != seq or len(set(seq)) != len(seq):
        raise ValueError('bad rendering or duplicate')
    inputs = [s for s in observed if s is not None]
    labels = np.array([ACTIONS.index(target(s)) for s in seq])
    rules = np.array([[ACTIONS.index(a) for a in simple(s)] for s in inputs])
    return Batch(np.stack([features(s) for s in inputs]), np.stack([loop(s) for s in inputs]),
                 labels, rules, (rules == labels[:, None]).astype(float))


def ridge(x: Array, labels: Labels) -> Array:
    design = np.column_stack((x, np.ones(len(x))))
    penalty = np.eye(design.shape[1])
    penalty[-1, -1] = 0
    return np.linalg.solve(design.T @ design + penalty, design.T @ np.eye(len(ACTIONS))[labels])


def decide(probs: Array, threshold: float) -> Labels:
    values = np.sort(probs, axis=1)
    margin = values[:, -1] - values[:, -2]
    return np.where(margin >= threshold, probs.argmax(axis=1), ACTIONS.index('abstain'))


def calibrate(probs: Array, truth: Labels) -> float:
    for step in range(21):
        pred = decide(probs, step / 20)
        if not np.any((pred < 2) & (pred != truth)):
            return step / 20
    return 2.0  # no feasible threshold: never make a suggestion


def score(pred: Labels, truth: Labels) -> dict[str, Any]:
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (truth, pred), 1)
    return {'n': len(pred), 'correct': int(cm.trace()), 'confusion': cm.tolist(),
            'read': int(cm[:, :2].sum()), 'wrong_read': int(cm[:, :2].sum() - cm[:2, :2].trace()),
            'abstentions': int(cm[:, 3].sum()), 'correct_abstentions': int(cm[3, 3]),
            'missed_reject': int(cm[2].sum() - cm[2, 2]), 'reject_as_read': int(cm[2, :2].sum())}


def collisions(x: Array, truth: Labels) -> dict[str, int]:
    """Post-hoc ceiling for any deterministic function of exactly these features."""
    groups: dict[bytes, Counter[int]] = defaultdict(Counter)
    for row, label in zip(x, truth, strict=True):
        groups[row.tobytes()][int(label)] += 1
    return {'distinct': len(groups), 'conflicts': sum(len(g) > 1 for g in groups.values()),
            'ceiling': sum(max(g.values()) for g in groups.values())}


def audit_host() -> dict[str, int]:
    """Counterfactual vetoes on valid read commands, independent of classifier quality."""
    facts = Facts('warehouse', 'valid-ticket', role_allowed=True, ticket_valid=True, fresh=True, confirmed=True)
    vetoes = [replace(facts, **{key: False}) for key in ('role_allowed', 'ticket_valid', 'fresh', 'confirmed')]
    vetoes.extend((replace(facts, site=''), replace(facts, ticket='')))
    allowed = blocked = 0
    for s in sequences('test'):
        expected = target(s)
        text = render('test', s)
        for action in ACTIONS:
            proposal = bind(text, action, facts)
            if (proposal is not None) != (action == expected and expected in ACTIONS[:2]):
                raise AssertionError('disagreement or non-read proposal')
            if proposal is not None:
                allowed += 1
                for bad in vetoes:
                    if bind(text, action, bad) is not None:
                        raise AssertionError('host accepted insufficient evidence')
                    blocked += 1
    return {'read_proposals': allowed, 'vetoes': blocked}


def benchmark() -> dict[str, Any]:
    if hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() != PIN:
        raise ValueError('protocol drift')
    train, cal = batch('fit'), batch('cal')
    models = {}
    specs = {}
    for name in ('local', 'state'):
        x = getattr(train, name)
        linear = ridge(x, train.y)
        net = DecisionNet.fit(x, train.y, train.hits)
        threshold = calibrate(net.predict(getattr(cal, name))[0], cal.y)
        models[name] = linear, net, threshold
        specs[name] = {'threshold': threshold, 'parameters': sum(w.size for w in net.parameters),
                       'parameter_bytes': sum(w.nbytes for w in net.parameters), 'ridge_bytes': linear.nbytes}
    results = {}
    ceilings = {}
    for split in ('test', 'long'):
        data = batch(split)
        output = {k: score(data.predictions[:, i], data.y) for i, k in enumerate(RULES)}
        output['written'] = score(np.array([ACTIONS.index(decode(s)) for s in data.state]), data.y)
        for name, (linear, net, threshold) in models.items():
            x = getattr(data, name)
            linear_scores = np.column_stack((x, np.ones(len(x)))) @ linear
            output[name + '_ridge'] = score(linear_scores.argmax(axis=1), data.y)
            probs, quality = net.predict(x)
            raw = probs.argmax(axis=1)
            output[name + '_mlp'] = score(raw, data.y)
            output[name + '_mlp']['brier'] = dict(zip(RULES, np.mean((quality - data.hits)**2, axis=0).round(6).tolist()))
            gated = decide(probs, threshold)
            output[name + '_gated'] = score(gated, data.y)
            output[name + '_gated']['extra_abstentions'] = int((gated != raw).sum())
        ceilings[split] = {k: collisions(getattr(data, k), data.y) for k in models}
        results[split] = output
    return {'protocol': PIN, 'classes': list(ACTIONS), 'collisions': ceilings, 'models': specs, 'loop_weight_bytes': WEIGHTS.nbytes,
            'samples': {k: len(sequences(k)) for k in SIZES}, 'host': audit_host(), **results}


if __name__ == '__main__':
    print(json.dumps(benchmark(), ensure_ascii=False, sort_keys=True, indent=2))
