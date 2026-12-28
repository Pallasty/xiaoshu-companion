"""Bounded offline search for clipped recurrent bits. No model or policy publication."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from scripts.benchmark_xdm_r4d3d3a import collisions, score, simple
from scripts.xdm_decisionnet import ACTIONS, Array, DecisionNet, Labels
from scripts.xdm_tool_loop import LIMIT, SYMBOLS, WEIGHTS

EVENTS = SYMBOLS + 'U'


@dataclass(frozen=True)
class Bit:
    """One set column and at most one reset column; otherwise preserve state."""

    trigger: str
    reset: str = ''

    def row(self) -> list[int]:
        if self.trigger not in tuple(EVENTS) or self.reset not in ('', *EVENTS) or self.trigger == self.reset:
            raise ValueError('invalid bit')
        return [int(s == self.trigger) - int(s == self.reset) for s in EVENTS]


BANK = tuple(Bit(s, c) for s in EVENTS for c in ('', *EVENTS) if s != c)
Layout = tuple[Bit, ...]


def states(streams: list[str], extra: Layout = ()) -> Array:
    """Run the immutable C5 table plus optional rows, with a separate padding column."""
    if not streams or any(not 1 <= len(s) <= LIMIT for s in streams):
        raise ValueError('invalid stream length')
    if len(extra) > 2 or len(set(extra)) != len(extra):
        raise ValueError('invalid layout')
    table = np.zeros((3 + len(extra), len(EVENTS) + 1), dtype=np.int8)
    table[:3, :len(SYMBOLS)] = WEIGHTS
    for i, bit in enumerate(extra, 3):
        table[i, :-1] = bit.row()
    steps = np.full((len(streams), max(map(len, streams))), len(EVENTS), dtype=int)
    for i, seq in enumerate(streams):
        steps[i, :len(seq)] = [EVENTS.index(c) for c in seq]
    x = np.zeros((len(streams), len(table)))
    for column in steps.T:
        np.clip(x + table.T[column], 0, 1, out=x)
    return x


def propose(streams: list[str], y: Labels) -> Layout:
    """Use only fit labels to identify states that currently alias different actions."""
    def ceiling(bits: Layout) -> int:
        return collisions(states(streams, bits), y)['ceiling']

    current = ceiling(())
    if current == len(y):
        return ()
    ranked = [(bit, ceiling((bit,))) for bit in BANK]
    ranked.sort(key=lambda pair: (-pair[1], bool(pair[0].reset)))
    return tuple(bit for bit, count in ranked if count > current)[:2]


@dataclass(frozen=True)
class Model:
    layout: Layout
    net: DecisionNet

    def predict(self, streams: list[str]) -> Labels:
        return self.net.predict(states(streams, self.layout))[0].argmax(axis=1)


def acceptable(old: Labels, new: Labels, truth: Labels, legacy: NDArray[np.bool_]) -> bool:
    """Do not buy aggregate accuracy with forgetting, mistaken reads or missed refusals."""
    before, after = old == truth, new == truth
    gain = int(after.sum() - before.sum())
    must_be_correct = before | legacy | (new < 2) | (truth == ACTIONS.index('reject'))
    return len(truth) > 0 and 100 * gain >= len(truth) and bool(after[must_be_correct].all())


@dataclass(frozen=True)
class Search:
    baseline: Model
    selected: Model
    trace: list[dict]


def search(fit: list[str], y: Labels, cal: list[str], truth: Labels, *,
           legacy: NDArray[np.bool_] | None = None) -> Search:
    """Propose on FIT; refit each layout from scratch. CAL may veto, never update weights."""
    if y.shape != (len(fit),) or truth.shape != (len(cal),):
        raise ValueError('expected one action per stream')
    if legacy is None:
        legacy = np.array(['U' not in s for s in cal])
    if legacy.shape != truth.shape or legacy.dtype != np.bool_:
        raise ValueError('invalid legacy mask')
    rules = np.array([[ACTIONS.index(a) for a in simple(s)] for s in fit])
    hits = (rules == y[:, None]).astype(float)
    trace = []

    def train(layout: Layout, phase: str) -> tuple[Model, Labels]:
        x = states(fit, layout)
        model = Model(layout, DecisionNet.fit(x, y, hits))
        pred = model.predict(cal)
        result = score(pred, truth)
        trace.append({'phase': phase, 'rows': [b.row() for b in layout],
                      'parameters': sum(w.size for w in model.net.parameters),
                      'fit': collisions(x, y), 'cal_correct': result['correct'],
                      'wrong_read': result['wrong_read'], 'missed_reject': result['missed_reject'],
                      'legacy_errors': int(np.count_nonzero((pred != truth) & legacy))})
        return model, pred

    base, old = train((), 'base')
    candidates = propose(fit, y)
    if not candidates:
        trace[-1]['decision'] = 'no_ceiling_gain'
        return Search(base, base, trace)
    expanded, new = train(candidates, 'grow')
    trace[-1]['forgotten'] = int(np.count_nonzero((old == truth) & (new != truth)))
    if not acceptable(old, new, truth, legacy):
        trace[-1]['decision'] = 'rollback'
        return Search(base, base, trace)
    trace[-1]['decision'] = 'accept'
    selected = expanded
    if len(candidates) == 2:
        reference = expanded.predict(fit)
        for bit in candidates:
            small, pred = train((bit,), 'prune')
            same = np.array_equal(pred, new) and np.array_equal(small.predict(fit), reference)
            if same and acceptable(old, pred, truth, legacy) and selected is expanded:
                selected = small
                trace[-1]['decision'] = 'accept'
            else:
                trace[-1]['decision'] = 'retain_previous'
    return Search(base, selected, trace)
