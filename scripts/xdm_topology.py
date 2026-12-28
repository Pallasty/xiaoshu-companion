"""Bounded FIT-only structural learning on one newly grown fan-out."""

from __future__ import annotations

import numpy as np

from scripts.xdm_decisionnet import ACTIONS, WIDTH, DecisionNet
from scripts.xdm_lifecycle import _copy
from scripts.xdm_parent import Pool


def search_mask(net: DecisionNet, fit: Pool) -> int:
    """Minimize (FIT errors, edge count, bitmask), grouping duplicate examples."""
    if fit.length:
        raise ValueError('expected FIT')
    x, first, inverse, counts = np.unique(fit.x[fit.cut:], axis=0, return_index=True,
                                          return_inverse=True, return_counts=True)
    y = fit.y[fit.cut:][first]
    if not np.all(x[:, -1] == 1) or not np.array_equal(y[inverse], fit.y[fit.cut:]):
        raise ValueError('expected consistent active-only data')
    offsets = x[:, :-1] @ net.w[:-1] + net.b
    losses = np.empty(1 << WIDTH, dtype=np.int64)
    for start in range(0, len(losses), 1024):
        masks = np.arange(start, start + 1024)
        edges = (masks[:, None] >> np.arange(WIDTH)) & 1
        hidden = np.tanh(offsets[None, :, :] + (edges * net.w[-1])[:, None, :])
        logits = hidden @ net.out[:, :len(ACTIONS)] + net.bias[:len(ACTIONS)]
        errors = (logits.argmax(axis=2) != y) @ counts
        losses[masks] = errors * (WIDTH + 1) + edges.sum(axis=1)
    return int(losses.argmin())


def magnitude(net: DecisionNet, edges: int) -> int:
    order = np.argsort(-np.abs(net.w[-1]), kind='stable')
    return sum(1 << int(i) for i in order[:edges])


def prune(net: DecisionNet, mask: int) -> DecisionNet:
    if not 0 <= mask < 1 << WIDTH:
        raise ValueError('invalid mask')
    result = _copy(net)
    result.w[-1] *= (mask >> np.arange(WIDTH)) & 1
    return result
