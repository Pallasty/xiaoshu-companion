"""C10 offline contextual routing. Independent tasks share no parameters."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from typing import TypeAlias

import numpy as np

from scripts.xdm_decisionnet import Array
from scripts.xdm_premises import ALL, Bits, Space
from scripts.xdm_relations import FIT, table

Params: TypeAlias = tuple[Array, ...]
SEEDS = (41, 42, 43)
PAIRS = tuple(combinations(range(4), 2))
FAMILIES = ('and', 'or', 'xor', 'unless', 'unless')
POOLS = {'full': FIT, 'scarce': ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 1, 1, 1))}
TASKS = tuple((w, (7 * w + 11) % 30) for w in range(30))
STEPS = 200


def truth(column: int, x: Bits) -> bool:
    """Independent Boolean oracle, not used by the learner or its feature generator."""
    pair, op = divmod(column, 5)
    i, j = PAIRS[pair]
    a, b = bool(x[i]), bool(x[j])
    return (a and b, a or b, a != b, a and not b, b and not a)[op]


def labels(cases: Space) -> Array:
    return np.array([[truth(c, x) for c in task for x in cases] for task in TASKS], dtype=float)


def design(cases: Space) -> tuple[Array, Array, Array]:
    context = np.repeat(np.eye(2), len(cases), axis=0)
    raw = np.tile(np.array(cases, dtype=float), (2, 1))
    bank = table('relations', 0)[[ALL.index(x) for x in cases] * 2]
    return context, np.column_stack((raw, context)), bank


def adam(start: Params, gradient: Callable[[Params], Params], steps: int) -> Params:
    """Fresh moments per call; never mutate checkpoint arrays."""
    params = tuple(p.copy() for p in start)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for i, (p, g) in enumerate(zip(params, gradient(params), strict=True)):
            m[i] *= .9
            m[i] += .1 * g
            v[i] *= .999
            v[i] += .001 * g**2
            p -= .03 * (m[i] / (1 - .9**t)) / (np.sqrt(v[i] / (1 - .999**t)) + 1e-8)
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError('nonfinite model')
    return params


def initial(seed: int, tied: bool = False) -> Array:
    return np.random.Generator(np.random.PCG64(seed)).normal(0, .01, (1 if tied else 2, 30))


def softmax(z: Array) -> Array:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def gate_gradient(z: Array, contexts: Array, bank: Array, y: Array) -> Array:
    """Batched derivative of half MSE, averaging rows but not tasks."""
    p = softmax(z)
    predicted = ((contexts @ p) * bank).sum(axis=-1)
    upstream = contexts.T @ ((predicted - y)[..., None] * bank) / len(bank)
    return p * (upstream - (p * upstream).sum(axis=-1, keepdims=True))


def train_gate(z: Array, contexts: Array, bank: Array, y: Array, steps: int) -> Array:
    if (not len(bank) or z.shape[-1] != 30 or contexts.shape != (len(bank), z.shape[-2])
            or bank.shape != (len(bank), 30) or y.shape != (*z.shape[:-2], len(bank))
            or not np.isin(y, (0, 1)).all()):
        raise ValueError('inconsistent gate batch')
    return adam((z,), lambda p: (gate_gradient(p[0], contexts, bank, y),), steps)[0]


def dense_gradient(params: Params, x: Array, y: Array) -> Params:
    w, b, v, bias = params
    hidden = np.tanh(x @ w + b)
    score = hidden @ v + bias
    delta = (.5 + .5 * np.tanh(score / 2) - y[..., None]) / len(x)
    trunk = (delta @ v.swapaxes(-1, -2)) * (1 - hidden**2)
    return (x.T @ trunk, trunk.sum(axis=-2, keepdims=True),
            hidden.swapaxes(-1, -2) @ delta, delta.sum(axis=-2, keepdims=True))


def train_dense(seed: int, x: Array, y: Array, width: int) -> Params:
    rng = np.random.Generator(np.random.PCG64(seed))

    def weight(d: int, h: int) -> Array:
        return np.repeat(rng.normal(0, (2 / (d + h))**.5, (1, d, h)), len(y), axis=0)

    params = (weight(x.shape[1], width), np.zeros((len(y), 1, width)),
              weight(width, 1), np.zeros((len(y), 1, 1)))
    return adam(params, lambda p: dense_gradient(p, x, y), STEPS)


def dense_predict(params: Params, x: Array) -> Array:
    w, b, v, bias = params
    return (np.tanh(x @ w + b) @ v + bias)[..., 0] >= 0


def selected(column: int, x: Bits) -> int:
    """Evaluate exactly one relation, without building the truth table."""
    if not 0 <= column < 30:
        raise ValueError('unknown relation')
    pair, op = divmod(column, 5)
    i, j = PAIRS[pair]
    a, b = x[i], x[j]
    if op == 0:
        return max(0, a + b - 1)
    if op == 1:
        return min(1, a + b)
    if op == 2:
        return abs(a - b)
    return max(0, a - b if op == 3 else b - a)


def routed(z: Array, cases: Space, k: int, permutation: Array | None = None) -> tuple[Array, list[list[int]]]:
    """Cache one list of active primitives per context; no dense bank at inference."""
    if not 1 <= k <= 30 or z.shape not in ((1, 30), (2, 30)):
        raise ValueError('invalid routing shape or budget')
    routes = []
    actions = []
    for row in np.broadcast_to(z, (2, 30)):
        indices = np.argsort(-row, kind='stable')[:k]
        weights = softmax(row[indices])
        if permutation is not None:
            indices = permutation[indices]
        routes.append(indices.tolist())
        values = np.array([[selected(int(i), x) for i in indices] for x in cases])
        actions.extend(values @ weights >= .5)
    return np.array(actions), routes


def hypotheses(cases: Space, y: Array) -> tuple[tuple[int, ...], ...]:
    bank = design(cases)[2]
    if y.shape != (len(bank),):
        raise ValueError('wrong observation count')
    result = []
    for part in (slice(None, len(cases)), slice(len(cases), None)):
        match = np.flatnonzero((bank[part] == y[part, None]).all(axis=0))
        result.append(tuple(int(i) for i in match))
    return tuple(result)


def consensus(space: tuple[tuple[int, ...], ...], cases: Space) -> Array:
    """-1 is unknown, including inconsistent evidence."""
    out = []
    for choices in space:
        for x in cases:
            votes = {selected(c, x) for c in choices}
            out.append(votes.pop() if len(votes) == 1 else -1)
    return np.array(out, dtype=float)
