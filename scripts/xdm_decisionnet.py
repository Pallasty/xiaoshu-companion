"""Small offline NumPy decision head. No inference backend or dispatch dependency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]
Labels: TypeAlias = NDArray[np.int64]
ACTIONS = ('stock', 'history', 'reject', 'abstain')
WIDTH = 16
SEED = 43051


@dataclass
class DecisionNet:
    """One tanh trunk, categorical action logits and independent success logits."""

    w: Array
    b: Array
    out: Array
    bias: Array

    @classmethod
    def initialize(cls, inputs: int, candidates: int = 2) -> DecisionNet:
        if inputs < 1 or candidates < 1:
            raise ValueError('invalid head dimensions')
        rng = np.random.default_rng(SEED)
        outputs = len(ACTIONS) + candidates
        return cls(rng.normal(0, (2 / (inputs + WIDTH)) ** .5, (inputs, WIDTH)),
                   np.zeros(WIDTH), rng.normal(0, (2 / (WIDTH + outputs)) ** .5, (WIDTH, outputs)),
                   np.zeros(outputs))

    @property
    def parameters(self) -> tuple[Array, ...]:
        return self.w, self.b, self.out, self.bias

    def _forward(self, x: Array) -> tuple[Array, Array, Array, Array]:
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.w) or not np.isfinite(x).all():
            raise ValueError('invalid features')
        hidden = np.tanh(x @ self.w + self.b)
        logits = hidden @ self.out + self.bias
        if not np.isfinite(logits).all():
            raise ValueError('non-finite scores')
        action, quality = np.split(logits, [len(ACTIONS)], axis=1)
        shifted = action - action.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return hidden, log_probs, quality, np.exp(-np.logaddexp(0, -quality))

    def predict(self, x: Array) -> tuple[Array, Array]:
        """Return action distribution and per-candidate estimates, not permission."""
        _, log_probs, _, quality = self._forward(x)
        return np.exp(log_probs), quality

    def loss_grad(self, x: Array, actions: Labels, hits: Array) -> tuple[float, tuple[Array, ...]]:
        """NaN marks unknown candidate outcomes; ignore rather than impute failure."""
        hidden, logs, logits, quality = self._forward(x)
        if (actions.shape != (len(x),) or actions.dtype.kind not in 'iu'
                or (actions < 0).any() or (actions >= len(ACTIONS)).any()):
            raise ValueError('invalid action target')
        valid = ~np.isnan(hits)
        if hits.shape != quality.shape or not np.isin(hits[valid], (0, 1)).all():
            raise ValueError('invalid candidate labels')
        scale = .25 / max(1, int(valid.sum()))
        pos = np.arange(len(x)), actions
        qloss = np.logaddexp(0, logits[valid]) - hits[valid] * logits[valid]
        loss = -logs[pos].mean() + scale * qloss.sum()
        da = np.exp(logs)
        da[pos] -= 1
        dq = np.zeros_like(quality)
        dq[valid] = (quality[valid] - hits[valid]) * scale
        delta = np.hstack((da / len(x), dq))
        trunk = (delta @ self.out.T) * (1 - hidden**2)
        return float(loss), (x.T @ trunk, trunk.sum(axis=0), hidden.T @ delta, delta.sum(axis=0))

    @classmethod
    def fit(cls, x: Array, actions: Labels, hits: Array) -> DecisionNet:
        """Fixed full-batch AdamW; no evaluation or calibration input."""
        if x.ndim != 2 or hits.ndim != 2:
            raise ValueError('expected matrices')
        net = cls.initialize(x.shape[1], hits.shape[1])
        first = [np.zeros_like(w) for w in net.parameters]
        second = [np.zeros_like(w) for w in net.parameters]
        for step in range(1, 401):
            _, grads = net.loss_grad(x, actions, hits)
            for w, g, m, v in zip(net.parameters, grads, first, second, strict=True):
                m *= .9
                m += .1 * g
                v *= .999
                v += .001 * g**2
                if w.ndim == 2:
                    w *= 1 - .02 * .001
                w -= .02 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        return net
