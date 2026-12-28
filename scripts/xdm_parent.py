"""Offline C4: source-local clipped recurrence, shared action head and rule veto."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts.benchmark_xdm_r4d3d3b import labels, sequences
from scripts.xdm_decisionnet import ACTIONS, Array, DecisionNet, Labels
from scripts.xdm_loop_search import EVENTS, acceptable
from scripts.xdm_tool_loop import LIMIT

BITS = 'SHWUP'
EVENTS7 = EVENTS + 'P'
VOCAB = EVENTS7 + BITS.lower()
# h' = clip(I h + D one_hot(event), 0, 1); N contributes zero.
DELTA = np.array([[int(c == b) - int(c in ('C', b.lower())) for b in BITS]
                  for c in VOCAB], dtype=np.int8)
DELTA.flags.writeable = False


def _indices(stream: str) -> list[int]:
    if not isinstance(stream, str) or not 1 <= len(stream) <= LIMIT:
        raise ValueError('invalid event stream')
    return [VOCAB.index(c) for c in stream]


def states(rows: list[str], width: int) -> Array:
    """Independent zero initial states; pad with N, not a reset."""
    if not rows or width not in (3, 4, 5):
        raise ValueError('invalid batch')
    encoded = [_indices(s) for s in rows]
    ids = np.full((len(rows), max(map(len, encoded))), VOCAB.index('N'))
    for i, row in enumerate(encoded):
        ids[i, :len(row)] = row
    x = np.zeros((len(rows), width))
    for column in ids.T:
        np.clip(x + DELTA[column, :width], 0, 1, out=x)
    return x


def rule(x: Array) -> Labels:
    """Program baseline on all five facts; never infer permissions from logits."""
    s, h, w, u, p = x.astype(bool).T
    return np.where(w, ACTIONS.index('reject'), np.where(u | p | (s == h),
                    ACTIONS.index('abstain'), h.astype(np.int64)))


def actions(net: DecisionNet, x: Array) -> Labels:
    return net.predict(x[:, :len(net.w)])[0].argmax(axis=1)


class WorkingMemory:
    """Two host-supplied slots. Model upgrades do not own or rewrite these facts."""

    def __init__(self) -> None:
        self._slots = np.zeros((2, len(BITS)))

    @property
    def facts(self) -> Array:
        return self._slots.copy()

    def feed(self, source: int, stream: str) -> None:
        if type(source) is not int or source not in (0, 1):
            raise ValueError('unknown source')
        steps = _indices(stream)  # validate the whole message before mutating
        slot = self._slots[source]
        for i in steps:
            np.clip(slot + DELTA[i], 0, 1, out=slot)

    def advise(self, net: DecisionNet) -> tuple[Labels, Labels]:
        raw = actions(net, self._slots)
        allowed = rule(self._slots)
        guarded = np.where(allowed == ACTIONS.index('reject'), allowed,
                           np.where(raw == allowed, raw, ACTIONS.index('abstain')))
        return raw, guarded


def binary(width: int) -> Array:
    return np.array(list(product((0., 1.), repeat=width)))


def grow(net: DecisionNet) -> DecisionNet:
    if len(net.w) not in (3, 4):
        raise ValueError('unexpected parent width')
    return DecisionNet(np.pad(net.w, ((0, 1), (0, 0))), net.b.copy(), net.out.copy(), net.bias.copy())


@dataclass(frozen=True)
class Pool:
    x: Array
    y: Labels
    cut: int
    length: int

    @classmethod
    def make(cls, width: int, length: int = 0) -> Pool:
        """FIT (0) uses active-only new pool. CAL/TEST keep even cancelled streams."""
        if width not in (4, 5) or length not in (0, 4, 5):
            raise ValueError('invalid course')
        event = BITS[width - 1]
        streams = sequences(*((length,) if length else (1, 2, 3)), alphabet=EVENTS7[:width + 2])
        old = [s for s in streams if event not in s]
        if length and width == 5:
            old.sort(key=lambda s: 'U' in s)  # C5, U-only, then P; do not reorder FIT
        rows = old + [s for s in streams if event in (s if length else s.rpartition('C')[2])]
        x = states(rows, width)
        # Independent B oracle: P and U have equal action consequences, not equal lifetimes.
        y = labels([s.replace('P', 'U') for s in rows])
        x.flags.writeable = y.flags.writeable = False
        return cls(x, y, len(old), length)


def calibrate(parent: DecisionNet, candidate: DecisionNet) -> tuple[int, int, bool]:
    cal = Pool.make(len(parent.w) + 1, 4)
    old, new = actions(parent, cal.x), actions(candidate, cal.x)
    passed = acceptable(old, new, cal.y, np.arange(len(cal.y)) < cal.cut)
    return int((old == cal.y).sum()), int((new == cal.y).sum()), passed
