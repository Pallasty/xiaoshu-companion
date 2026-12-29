"""C9 synthetic relation bank and independent, batched residual learners."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_parent import binary
from scripts.xdm_premises import ALL, Bits, Space
from scripts.xdm_residual import Network

FIT = tuple(x for x in ALL if sum(x) in (1, 3, 4))
FINAL = tuple(x for x in ALL if sum(x) in (0, 2))
FEATURES = ('raw', 'relations', 'shuffle', 'random', 'wide')
MODES = ('joint', 'separate')
STEPS = 400


@dataclass(frozen=True)
class Pattern:
    op: str
    i: int
    j: int

    def answer(self, x: Bits) -> bool:
        if self.op == 'xor':
            return x[self.i] != x[self.j]
        return bool(x[self.i] and not x[self.j])


WORLDS = (tuple(Pattern('xor', i, j) for i, j in combinations(range(4), 2))
          + tuple(Pattern('unless', i, j) for i, j in permutations(range(4), 2)))


def table(feature: str, seed: int) -> Array:
    """Unlabelled feature dictionary; shuffle permutes complete rows, not columns."""
    x = binary(4)
    if feature == 'wide':
        return np.zeros((len(x), 0))
    if feature == 'raw':
        return np.zeros((len(x), 30))
    if feature == 'random':
        rng = np.random.Generator(np.random.PCG64(seed + 10000))
        return ((2 * x - 1) @ rng.normal(size=(4, 30)) >= 0).astype(np.float64)
    if feature not in ('relations', 'shuffle'):
        raise ValueError('unknown feature bank')
    columns = []
    for i, j in combinations(range(4), 2):
        a, b = x[:, i], x[:, j]
        columns.extend((np.maximum(a + b - 1, 0), np.minimum(a + b, 1), np.abs(a - b),
                        np.maximum(a - b, 0), np.maximum(b - a, 0)))
    bank = np.column_stack(columns)
    if feature == 'shuffle':
        bank = bank[np.random.Generator(np.random.PCG64(seed + 9000)).permutation(len(x))]
    return bank


def scoped(cases: Space) -> Array:
    """Emit open / blocked twins in the C5 eight-column layout."""
    return np.array([[a, b, block, c, d, 1, 0, 0] for a, b, c, d in cases for block in (0, 1)], dtype=float)


def inputs(x: Array, feature: str, seed: int, mode: str) -> tuple[Array, Array]:
    if mode not in MODES:
        raise ValueError('unknown training target')
    visible = x.copy()
    if mode == 'separate':
        visible[visible[:, 5] == 1, 2] = 0
    if feature == 'wide':
        return visible, visible[:, :5]
    index = (visible[:, [0, 1, 3, 4]] @ np.array([8, 4, 2, 1])).astype(np.int64)
    return visible, np.column_stack((visible, table(feature, seed)[index]))


def targets(cases: Space, *, joint: bool = True) -> Labels:
    return np.array([[(2 if joint and block else (0 if w.answer(x) else 3))
                      for x in cases for block in (0, 1)] for w in WORLDS], dtype=np.int64)


def size(feature: str) -> tuple[int, int]:
    return (5, 64) if feature == 'wide' else (38, 16)


def training_mac(feature: str) -> int:
    d, h = size(feature)
    return STEPS * 2 * len(FIT) * (2 * d + 12) * h


@dataclass(frozen=True)
class Experts:
    """Leading axis is the world. No gradients, statistics or weights shared across worlds."""

    feature: str
    seed: int
    mode: str
    parameters: tuple[Array, ...]
    isolate: bool = False
    fit_targets: tuple[tuple[int, ...], ...] = ()
    fresh: bool = False

    @classmethod
    def initialize(cls, feature: str, seed: int, mode: str) -> Experts:
        if feature not in FEATURES or mode not in MODES:
            raise ValueError('invalid treatment')
        d, h = size(feature)
        rng = np.random.Generator(np.random.PCG64(seed))
        w = rng.normal(0, (2 / (d + h))**.5, (d, h))
        params = (np.repeat(w[None], len(WORLDS), axis=0), np.zeros((len(WORLDS), 1, h)),
                  np.zeros((len(WORLDS), h, 4)), np.zeros((len(WORLDS), 1, 4)))
        return cls(feature, seed, mode, params)

    def offset(self, parent: Network, visible: Array) -> Array:
        base = parent.logits(visible)
        return base * (1 - visible[:, 5:6]) if self.isolate else base

    def logits(self, parent: Network, x: Array) -> Array:
        visible, features = inputs(x, self.feature, self.seed, self.mode)
        w, b, v, bias = self.parameters
        residual = np.tanh(features @ w + b) @ v + bias
        return self.offset(parent, visible) + x[:, 5:6] * residual

    def train(self, parent: Network, labels: Labels, *, readout_only: bool = False) -> Experts:
        """Full-batch AdamW from an isolated copy; always reset moments."""
        if labels.shape != (len(WORLDS), 2 * len(FIT)) or not np.isin(labels, [0, 2, 3]).all():
            raise ValueError('invalid FIT labels')
        if self.mode == 'separate' and not np.array_equal(labels[:, ::2], labels[:, 1::2]):
            raise ValueError('separate targets cannot depend on prohibition')
        visible, x = inputs(scoped(FIT), self.feature, self.seed, self.mode)
        offset = self.offset(parent, visible)
        params = tuple(p.copy() for p in self.parameters)
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        truth = np.eye(4)[labels]
        for step in range(1, STEPS + 1):
            grads = gradients(params, x, offset, truth)
            for i, (p, g) in enumerate(zip(params, grads, strict=True)):
                if readout_only and i < 2:
                    continue
                m[i] *= .9
                m[i] += .1 * g
                v[i] *= .999
                v[i] += .001 * g**2
                if i in (0, 2):
                    p *= 1 - .02 * .001
                p -= .02 * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
        for p in params:
            if not np.isfinite(p).all():
                raise ValueError('nonfinite parameters')
            p.flags.writeable = False
        pristine = not self.fit_targets and not readout_only and all(
            np.array_equal(a, b) for a, b in zip(self.parameters, Experts.initialize(
                self.feature, self.seed, self.mode).parameters, strict=True))
        return Experts(self.feature, self.seed, self.mode, params, self.isolate,
                       tuple(tuple(map(int, row)) for row in labels), pristine)


def gradients(params: tuple[Array, ...], x: Array, offset: Array, truth: Array) -> tuple[Array, ...]:
    """Gradient on new-scope rows only; the old gate is identically zero."""
    w, b, v, bias = params
    hidden = np.tanh(x @ w + b)
    logits = offset + hidden @ v + bias
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    delta = (exp / exp.sum(axis=-1, keepdims=True) - truth) / len(x)
    trunk = (delta @ v.swapaxes(1, 2)) * (1 - hidden**2)
    return (x.T @ trunk, trunk.sum(axis=1, keepdims=True),
            hidden.swapaxes(1, 2) @ delta, delta.sum(axis=1, keepdims=True))
