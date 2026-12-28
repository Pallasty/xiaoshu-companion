"""C6 bounded offline development. No final labels enter these decisions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Callable

import numpy as np

from scripts.xdm_lifecycle import _digest, _encode
from scripts.xdm_residual import TRAIN_MAC, Network, Strategy, learn
from scripts.xdm_revision import Census

ORDER = (Strategy.ROW, Strategy.THAW, Strategy.EXPERT)


class Policy(StrEnum):
    ROW = 'row'
    THAW = 'thaw'
    EXPERT = 'expert'
    COLD = 'cold'
    DIARY = 'diary'


def context(parent: Network, fit: Census, encoding: str) -> str:
    """Do not key on task name, day, raw wording, DEV outcomes or final labels."""
    if parent.lesson != 0 or fit.split != 'fit':
        raise ValueError('expected C4 root and canonical FIT')
    weights = [[w.tolist() for w in block.parameters] for block in parent.blocks]
    return _digest(['c6-desk-v1', encoding, weights, fit.x.tolist(), fit.y.tolist()])


@dataclass(frozen=True)
class Check:
    correct: int
    total: int
    lost_old: int
    misreads: int
    missed_reject: int
    fresh_reads: int
    read_targets: int

    @property
    def passed(self) -> bool:
        return self.correct == self.total


def check(net: Network, data: Census) -> Check:
    pred = net.logits(data.x).argmax(axis=1)
    ok = pred == data.y
    fresh = np.arange(len(ok)) >= 32  # membership comes from the stream, not the damaged encoder
    return Check(int(ok.sum()), len(ok), int((~fresh & ~ok).sum()), int(((pred < 2) & ~ok).sum()),
                 int(((data.y == 2) & ~ok).sum()), int((fresh & ok & (pred < 2)).sum()),
                 int((fresh & (data.y < 2)).sum()))


@dataclass(frozen=True)
class Attempt:
    method: Strategy
    fit: Check
    dev: Check
    initial_error: float
    mac: int

    @property
    def passed(self) -> bool:
        return self.initial_error <= 1e-12 and self.fit.passed and self.dev.passed


@dataclass(frozen=True)
class Candidate:
    net: Network
    attempt: Attempt


def develop(parent: Network, fit: Census, dev: Census, method: Strategy, seed: int) -> Candidate:
    if fit.split != 'fit' or dev.split != 'dev' or method not in ORDER:
        raise ValueError('invalid development request')
    growth = learn(parent, fit, method, seed)
    net = growth.candidate
    cost = (TRAIN_MAC + growth.cache_mac + 192 * len(fit.y)
            + (len(fit.y) + len(dev.y)) * net.mac_per_example)
    return Candidate(net, Attempt(method, check(net, fit), check(net, dev), growth.initial_error, cost))


@dataclass(frozen=True)
class Day:
    key: str
    day: int
    attempts: tuple[Attempt, ...]

    @property
    def failed(self) -> set[Strategy]:
        return {a.method for a in self.attempts if not a.passed}

    def record(self) -> dict[str, Any]:
        return {'key': self.key, 'day': self.day, 'attempts': [{**asdict(a), 'passed': a.passed}
                                                             for a in self.attempts]}


    def snapshot(self) -> bytes:
        """Serialize local development experience, never weights or final outcomes."""
        data = self.record()
        return _encode({'day': data, 'digest': _digest(data)})

    @classmethod
    def restore(cls, blob: bytes) -> Day:
        """Resume a trusted local diary; checksum detects damage, not forgery."""
        try:
            value = json.loads(blob)['day']
            attempts = tuple(Attempt(Strategy(a['method']), Check(**a['fit']), Check(**a['dev']),
                                     a['initial_error'], a['mac']) for a in value['attempts'])
            day = cls(value['key'], value['day'], attempts)
            if (type(day.day) is not int or day.day not in (1, 2) or not 1 <= len(attempts) <= day.day
                    or any(a.method not in ORDER for a in attempts) or any(a.passed for a in attempts[:-1])
                    or len(set(a.method for a in attempts)) != len(attempts) or day.snapshot() != blob):
                raise ValueError('invalid diary')
            return day
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError('malformed diary') from exc


def explore(policy: Policy, key: str, day: int, train: Callable[[Strategy], Candidate],
            history: Day | None = None) -> tuple[Day, Candidate | None]:
    """One request on day one, at most two on day two. A miss changes priority, not eligibility."""
    if day not in (1, 2) or history is not None and history.day >= day:
        raise ValueError('invalid encounter order')
    policy = Policy(policy)
    order = list(ORDER) if policy in (Policy.COLD, Policy.DIARY) else [Strategy(policy.value)]
    if policy == Policy.DIARY and history is not None and history.key == key:
        order.sort(key=history.failed.__contains__)
    attempts = []
    nominee = None
    for method in order[:day]:
        candidate = train(method)
        if candidate.attempt.method != method:
            raise ValueError('wrong candidate')
        attempts.append(candidate.attempt)
        if candidate.attempt.passed:
            nominee = candidate
            break
    return Day(key, day, tuple(attempts)), nominee


class Seal:
    """Single-use synthetic admission gate; failure retains the root, never tries a runner-up."""

    def __init__(self, parent: Network, nominee: Candidate | None) -> None:
        if nominee is not None and not nominee.attempt.passed:
            raise ValueError('not nominated')
        self.selected = parent
        self._nominee = nominee
        self._closed = False

    def decide(self, final: Census) -> Check | None:
        if self._closed or final.split != 'final':
            raise ValueError('final unavailable')
        self._closed = True
        if self._nominee is None:
            return None
        result = check(self._nominee.net, final)
        if result.passed:
            self.selected = self._nominee.net
        return result
