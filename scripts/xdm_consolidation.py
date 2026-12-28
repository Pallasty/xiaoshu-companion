"""Single-process publication rehearsal for explicit, synthetic C5 batches only."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from scripts.xdm_residual import Growth, Network, Strategy, learn
from scripts.xdm_revision import Census


@dataclass(frozen=True)
class Verdict:
    before: int
    after: int
    passed: bool


def judge(parent: Network, growth: Growth, cal: Census) -> Verdict:
    if cal.split != 'cal' or cal.lesson != growth.candidate.lesson or parent.lesson + 1 != cal.lesson:
        raise ValueError('expected next calibration set')
    before = int((parent.logits(cal.x).argmax(axis=1) == cal.y).sum())
    after = int((growth.candidate.logits(cal.x).argmax(axis=1) == cal.y).sum())
    return Verdict(before, after, growth.initial_error <= 1e-12 and before < after == len(cal.y))


@dataclass(frozen=True)
class Permit:
    batch: str
    epoch: int
    lesson: int
    strategy: Strategy
    seed: int


class Rehearsal:
    """Local test double, not an authorization service. No user input or live dispatch."""

    def __init__(self, stable: Network) -> None:
        self._history = [stable]
        self._epoch = 0
        self._issued: set[Permit] = set()
        self._ready: dict[Permit, Network] = {}

    @property
    def stable(self) -> Network:
        return self._history[-1]

    def allow(self, strategy: Strategy, seed: int, *, approved: bool = False) -> Permit:
        if approved is not True:
            raise PermissionError('explicit synthetic batch approval required')
        if self.stable.lesson >= 3 or type(seed) is not int or seed < 0:
            raise ValueError('invalid batch')
        permit = Permit(uuid4().hex, self._epoch, self.stable.lesson + 1, Strategy(strategy), seed)
        self._issued.add(permit)
        return permit

    def revoke(self, permit: Permit) -> None:
        self._issued.discard(permit)
        self._ready.pop(permit, None)

    def prepare(self, permit: Permit) -> Verdict:
        if permit not in self._issued:
            raise PermissionError('missing or consumed permit')
        self._issued.remove(permit)
        fit = Census.make(permit.lesson, 'fit')
        growth = learn(self.stable, fit, permit.strategy, permit.seed)
        result = judge(self.stable, growth, Census.make(permit.lesson, 'cal'))
        if result.passed:
            self._ready[permit] = growth.candidate
        return result

    def _advance(self) -> None:
        self._epoch += 1
        self._issued.clear()
        self._ready.clear()

    def publish(self, permit: Permit) -> bool:
        if permit not in self._ready or permit.epoch != self._epoch:
            return False
        self._history.append(self._ready[permit])
        self._advance()
        return True

    def rollback(self) -> None:
        if len(self._history) == 1:
            raise ValueError('no prior version')
        self._history.pop()
        self._advance()
