"""Explainable, synthetic advice ranking over fresh D2 paths. No dispatch or I/O."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum

from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4c3evidence import Evidence, Plan
from scripts.xdm_r4d1 import Estimate, Path
from scripts.xdm_r4d2 import Monitor, ResourceSnapshot
from scripts.xdm_r4d2d import OFF, ON, candidates
from server.session_kernel import TurnScope


@dataclass(frozen=True, slots=True)
class Quality:
    """Synthetic pre-decision estimates in permille. None is not a measured zero."""

    off: int | None = None
    on: int | None = None

    def __post_init__(self) -> None:
        for value in (self.off, self.on):
            if value is not None and (type(value) is not int or not 0 <= value <= 1000):
                raise ValueError("quality must be an integer in [0, 1000] or unknown")


@dataclass(frozen=True, slots=True)
class Weights:
    quality: int = 10
    latency: int = 1
    cost: int = 100
    switch: int = 300
    target_slack_ms: int = 1000
    shortfall: int = 2

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid weight: {item.name}")


@dataclass(frozen=True, slots=True)
class Score:
    path: Path
    slack_ms: int
    quality_points: int | None
    latency_penalty: int
    cost_penalty: int
    switch_penalty: int
    deadline_penalty: int

    @property
    def key(self) -> str:
        return self.path.bindings[-1][1]

    @property
    def utility(self) -> int:
        penalties = self.latency_penalty + self.cost_penalty + self.switch_penalty + self.deadline_penalty
        return -penalties if self.quality_points is None else self.quality_points - penalties


class Phase(Enum):
    INITIAL = "initial"
    RUNNING = "running"
    STABLE = "stable"
    DEGRADED = "degraded"
    INTERRUPTED = "interrupted"
    RECOVERING = "recovering"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class Decision:
    phase: Phase
    reason: str
    scores: tuple[Score, ...] = ()  # best first; empty for a rejection
    choice: str | None = None
    execution_authorized: bool = field(default=False, init=False)

    @property
    def preferred(self) -> str | None:
        return self.scores[0].key if self.scores else None


def _score(path: Path, quality: Quality, w: Weights, budget_ms: int, incumbent: str | None) -> Score:
    key = path.bindings[-1][1]
    points = None
    if quality.off is not None and quality.on is not None:
        points = (quality.on if key == ON else quality.off) * w.quality
    slack = budget_ms - path.total_ms
    return Score(path, slack, points, path.total_ms * w.latency, path.cost_units * w.cost,
                 w.switch if incumbent is not None and incumbent != key else 0,
                 max(0, w.target_slack_ms - slack) * w.shortfall)


class Advisor:
    """One plan per replay. Only D2 can supply or withdraw candidate paths."""

    def __init__(self, estimates: tuple[Estimate, ...], quality: Quality = Quality(),
                 weights: Weights = Weights()) -> None:
        if type(quality) is not Quality or type(weights) is not Weights:
            raise ValueError("invalid scoring configuration")
        self._monitor = Monitor(estimates)
        self._quality = quality
        self._weights = weights
        self._phase = Phase.INITIAL
        self._previous: str | None = None
        self._pending_version: int | None = None

    def observe(self, plan: Plan, scope: TurnScope, samples: tuple[Evidence, ...], now: int,
                snapshot: ResourceSnapshot) -> Decision:
        """Rank only current local advice paths; never renew a plan or an observation."""
        if self._phase is Phase.CLOSED:
            return Decision(Phase.CLOSED, "closed")
        result = self._monitor.observe(plan, scope, samples, now, snapshot).result
        if result.error:
            refreshable = result.error in ("snapshot_expired", "no_candidate")
            self._phase = Phase.INTERRUPTED if refreshable else Phase.CLOSED
            self._previous = self._pending_version = None
            return Decision(self._phase, result.error)
        if plan.host.goal is not Goal.ADVICE:
            self._phase = Phase.CLOSED
            return Decision(self._phase, "not_advice")

        available = candidates(result)
        incumbent = self._previous if self._previous in available else None
        deadline = min(snapshot.valid_through, min(sample.valid_through for sample in samples))
        scores = tuple(sorted(
            (_score(p, self._quality, self._weights, (deadline - now) * 1000, incumbent) for p in result.paths),
            key=lambda s: (-s.utility, s.key != incumbent, s.path.total_ms, s.path.cost_units, s.key),
        ))
        choice = scores[0].key
        pending = None
        if self._phase is Phase.INTERRUPTED:
            phase, reason = Phase.RECOVERING, "fresh_after_gap"
        elif self._previous is None:
            phase, reason = Phase.INITIAL, "first_choice"
        elif incumbent is None:
            phase, reason = Phase.DEGRADED, "prior_withdrawn"
        elif incumbent == OFF and choice == ON:
            phase = Phase.RUNNING
            if self._pending_version is None or self._pending_version == snapshot.version:
                pending = snapshot.version
                choice, reason = OFF, "await_fresh_win"
            else:
                reason = "confirmed_upgrade"
        elif incumbent == choice:
            phase, reason = Phase.STABLE, "retain"
        else:
            phase, reason = Phase.RUNNING, "lower_effort"
        self._pending_version = pending
        self._phase, self._previous = phase, choice
        return Decision(phase, reason, scores, choice)
