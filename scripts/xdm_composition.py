"""C11: four independent categorical gates for a shallow Boolean circuit."""

from __future__ import annotations

from itertools import product
from typing import TypeAlias

import numpy as np

from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_premises import ALL, Bits
from scripts.xdm_routing import STEPS, adam, softmax

Tree: TypeAlias = tuple[int, int, int, int]
PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
TREES: tuple[Tree, ...] = tuple(product(range(3), range(5), range(5), range(5)))
SOURCE = tuple(t for t in TREES if t[-1] != 2)
HELD = tuple(t for t in TREES if t[-1] == 2)
FIT = tuple(i for i, x in enumerate(ALL) if sum(x) in (1, 3, 4))
FEW = tuple(i for i in FIT if sum(ALL[i]) != 3)
POOL = tuple(i for i in FIT if i not in FEW)
FINAL = tuple(i for i in range(16) if i not in FIT)


def oracle(tree: Tree, x: Bits) -> int:
    def op(index: int, a: int, b: int) -> int:
        return (a & b, a | b, a ^ b, a & (1 - b), b & (1 - a))[index]

    pair, left, right, outer = tree
    a, b, c, d = (x[i] for i in PAIRINGS[pair])
    return op(outer, op(left, a, b), op(right, c, d))


def operations(a: Array, b: Array) -> Array:
    ab = a * b
    return np.stack((ab, a + b - ab, a + b - 2 * ab, a - ab, b - ab), axis=-1)


def inputs() -> Array:
    x = np.array(ALL, dtype=float)[:, np.array(PAIRINGS)]
    return operations(x[..., ::2], x[..., 1::2])


INPUTS = inputs()
BANK = np.column_stack([operations(INPUTS[:, p, 0, i], INPUTS[:, p, 1, j])[:, k]
                        for p, i, j, k in TREES])
WIDE = np.unique(BANK.T, axis=0)
NARROW = np.unique(BANK[:, [t[-1] != 2 for t in TREES]].T, axis=0)


def initial(seed: int, count: int, prior: bool = False) -> Array:
    z = np.random.Generator(np.random.PCG64(seed)).normal(0, .01, 18)
    if prior:
        z += np.log(1 + np.concatenate([np.bincount(col, minlength=n)
                                       for col, n in zip(zip(*SOURCE), (3, 5, 5, 5), strict=True)]))
    return np.repeat(z[None], count, axis=0)


def gates(z: Array) -> tuple[Array, Array, Array, Array]:
    return softmax(z[:, :3]), softmax(z[:, 3:8]), softmax(z[:, 8:13]), softmax(z[:, 13:])


def hard(z: Array) -> list[Tree]:
    p, a, b, c = gates(z)
    return [(int(i), int(j), int(k), int(l)) for i, j, k, l in
            zip(*(w.argmax(axis=1) for w in (p, a, b, c)), strict=True)]


def forward(z: Array, x: Array) -> tuple[Array, ...]:
    """x has shape [batch or 1, cases, pairing, child, operation]."""
    p, left, right, outer = gates(z)
    a = (x[..., 0, :] * left[:, None, None, :]).sum(axis=-1)
    b = (x[..., 1, :] * right[:, None, None, :]).sum(axis=-1)
    values = operations(a, b)
    branch = (values * outer[:, None, None, :]).sum(axis=-1)
    return (branch * p[:, None, :]).sum(axis=-1), p, left, right, outer, a, b, values, branch


def gradient(z: Array, x: Array, y: Array) -> Array:
    pred, p, left, right, outer, a, b, values, branch = forward(z, x)
    error = (pred - y) / y.shape[1]
    weighted = error[..., None] * p[:, None, :]
    # Each outer primitive is bilinear in the two child probabilities.
    u, v, w, s, t = outer.T[:, :, None, None]
    cross = u - v - 2 * w - s - t
    da = weighted * (v + w + s + cross * b)
    db = weighted * (v + w + t + cross * a)

    def back(prob: Array, upstream: Array) -> Array:
        return prob * (upstream - (prob * upstream).sum(axis=1, keepdims=True))

    return np.column_stack((back(p, (error[..., None] * branch).sum(axis=1)),
                            back(left, (da[..., None] * x[..., 0, :]).sum(axis=(1, 2))),
                            back(right, (db[..., None] * x[..., 1, :]).sum(axis=(1, 2))),
                            back(outer, (weighted[..., None] * values).sum(axis=(1, 2)))))


def learn(seed: int, ids: Labels, y: Array, prior: bool = False) -> Array:
    if (ids.shape != y.shape or y.ndim != 2 or not y.shape[1] or not np.isin(ids, FIT).all()
            or not np.isin(y, (0, 1)).all()):
        raise ValueError('invalid support batch')
    x = INPUTS[ids]
    z = initial(seed, len(y), prior)
    return adam((z,), lambda params: (gradient(params[0], x, y),), STEPS)[0]


def flat(seed: int, ids: tuple[int, ...], y: Array) -> Array:
    start = np.random.Generator(np.random.PCG64(seed)).normal(0, .01, (1, len(TREES)))
    x = BANK[list(ids)]

    def backward(params: tuple[Array, ...]) -> tuple[Array]:
        p = softmax(params[0])
        g = (p @ x.T - y) @ x / len(x)
        return (p * (g - (p * g).sum(axis=1, keepdims=True)),)

    z = adam((np.repeat(start, len(y), axis=0),), backward, STEPS)[0]
    return softmax(z) @ BANK.T
