"""C5 equal dense update budgets; gated residual experts or shared head adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from scripts.xdm_decisionnet import WIDTH, Array, DecisionNet, Labels
from scripts.xdm_lifecycle import BATCH, BUDGET
from scripts.xdm_revision import SIZES, Census

# xW, hV, dV, dh, dW. Excludes elementwise operations and cache construction.
TRAIN_MAC = BUDGET * BATCH * (2 * 8 * WIDTH + 3 * WIDTH * 4)


class Strategy(StrEnum):
    ROW = 'row'
    THAW = 'thaw'
    FULL = 'full'
    EXPERT = 'expert'
    PRUNED = 'pruned'


@dataclass(frozen=True)
class Block:
    gate: int | None
    w: Array
    b: Array
    v: Array
    bias: Array

    @property
    def parameters(self) -> tuple[Array, ...]:
        return self.w, self.b, self.v, self.bias

    def freeze(self) -> Block:
        for p in self.parameters:
            p.flags.writeable = False
        return self

    def logits(self, x: Array) -> Array:
        raw = np.tanh(x @ self.w + self.b) @ self.v + self.bias
        return raw if self.gate is None else raw * x[:, [self.gate]]

    def keep(self, indices: list[int]) -> Block:
        return Block(self.gate, self.w[:, indices], self.b[indices], self.v[indices], self.bias.copy())


@dataclass(frozen=True)
class Network:
    lesson: int
    blocks: tuple[Block, ...]

    @classmethod
    def inherit(cls, head: DecisionNet) -> Network:
        if len(head.w) != 5:
            raise ValueError('expected C4 stable parent')
        core = Block(None, np.pad(head.w, ((0, 3), (0, 0))), head.b.copy(),
                     head.out[:, :4].copy(), head.bias[:4].copy())
        return cls(0, (core.freeze(),))

    def logits(self, x: Array) -> Array:
        out = self.blocks[0].logits(x)
        for block in self.blocks[1:]:
            out += block.logits(x)
        return out

    @property
    def mac_per_example(self) -> int:
        return sum(12 * len(b.b) for b in self.blocks)


def gradients(block: Block, x: Array, y: Labels, offset: Array) -> tuple[Array, ...]:
    """Cross-entropy derivatives through the gate; cached parent is constant."""
    h = np.tanh(x @ block.w + block.b)
    gate = np.ones((len(x), 1)) if block.gate is None else x[:, [block.gate]]
    logits = offset + gate * (h @ block.v + block.bias)
    delta = np.exp(logits - logits.max(axis=1, keepdims=True))
    delta /= delta.sum(axis=1, keepdims=True)
    delta[np.arange(len(y)), y] -= 1
    delta *= gate / len(y)
    trunk = (delta @ block.v.T) * (1 - h**2)
    return x.T @ trunk, trunk.sum(axis=0), h.T @ delta, delta.sum(axis=0)


def masks(block: Block, strategy: Strategy, gate: int) -> tuple[Array, ...]:
    w, b, v, bias = (np.ones_like(p) for p in block.parameters)
    w[gate + 1:] = 0
    if strategy in (Strategy.ROW, Strategy.THAW):
        w[:gate] = 0
        b.fill(0)
    if strategy == Strategy.ROW:
        v.fill(0)
        bias.fill(0)
    return w, b, v, bias


def optimize(block: Block, fit: Census, offset: Array, seed: int, mask: tuple[Array, ...]) -> None:
    rng = np.random.Generator(np.random.PCG64(seed + 100 * fit.lesson))
    cut = SIZES[fit.lesson - 1]
    first = [np.zeros_like(p) for p in block.parameters]
    second = [np.zeros_like(p) for p in block.parameters]
    for step in range(1, BUDGET + 1):
        batch = np.concatenate((rng.integers(cut, len(fit.x), BATCH // 2), rng.integers(0, cut, BATCH // 2)))
        grads = gradients(block, fit.x[batch], fit.y[batch], offset[batch])
        for p, g, m, v, allow in zip(block.parameters, grads, first, second, mask, strict=True):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g**2
            if p.ndim == 2:
                p *= 1 - .02 * .001 * allow
            p -= allow * .02 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)


def prune(block: Block, fit: Census, offset: Array) -> tuple[Block, int]:
    """Greedy FIT-only deletion with a non-shrinking set of correct actions."""
    if fit.split != 'fit' or block.gate is None:
        raise ValueError('expected FIT and a residual block')
    keep = list(range(len(block.b)))
    cost = 0

    def correct(indices: list[int]) -> Array:
        nonlocal cost
        cost += 12 * len(indices) * len(fit.x)
        logits = offset + block.keep(indices).logits(fit.x)
        return (logits.argmax(axis=1) == fit.y).astype(np.float64)

    best = correct(keep)
    for unit in np.argsort(np.linalg.norm(block.v, axis=1), kind='stable'):
        remaining = [i for i in keep if i != unit]
        trial = correct(remaining)
        if np.all(trial >= best):
            best, keep = trial, remaining
    return block.keep(keep), cost


@dataclass(frozen=True)
class Growth:
    candidate: Network
    initial_error: float
    trainable: int
    cache_mac: int
    prune_mac: int


def learn(parent: Network, fit: Census, strategy: Strategy, seed: int) -> Growth:
    strategy = Strategy(strategy)
    if fit.split != 'fit' or fit.lesson != parent.lesson + 1:
        raise ValueError('expected next FIT lesson')
    gate = 4 + fit.lesson
    residual = strategy in (Strategy.EXPERT, Strategy.PRUNED)
    if residual:
        rng = np.random.Generator(np.random.PCG64(seed + 1000 * fit.lesson))
        w = rng.normal(0, (2 / (gate + 1 + WIDTH))**.5, (8, WIDTH))
        w[gate + 1:] = 0
        block = Block(gate, w, np.zeros(WIDTH), np.zeros((WIDTH, 4)), np.zeros(4))
        prefix = parent.blocks
    else:
        if len(parent.blocks) != 1:
            raise ValueError('shared strategies require a single core')
        block = Block(None, *(p.copy() for p in parent.blocks[0].parameters))
        prefix = ()
    before = parent.logits(fit.x)
    offset = before if residual else np.zeros_like(before)
    error = float(np.max(np.abs(offset + block.logits(fit.x) - before)))
    mask = masks(block, strategy, gate)
    optimize(block, fit, offset, seed, mask)
    prune_cost = 0
    if strategy == Strategy.PRUNED:
        block, prune_cost = prune(block, fit, offset)
    net = Network(fit.lesson, prefix + (block.freeze(),))
    return Growth(net, error, int(sum(m.sum() for m in mask)), len(fit.x) * parent.mac_per_example, prune_cost)
