"""Synthetic, one-sided timing reserves. No model dispatch or changes to D3 advice."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import numpy as np

from scripts.xdm_r4d2 import Slot
from scripts.xdm_r4d2d import OFF, ON
from scripts.xdm_r4d3 import Decision


class Split(Enum):
    FIT = "fit"
    CALIBRATION = "calibration"
    DEVELOPMENT = "development"
    EVALUATION = "evaluation"
    STRESS = "stress"


class Method(Enum):
    ZERO = "zero"
    FIXED = "fixed"
    PROPORTIONAL = "proportional"
    HYBRID = "hybrid"
    GROUP = "group_q95"
    RIDGE = "ridge_q95"


@dataclass(frozen=True, slots=True)
class Workload:
    """Pre-decision features of the frozen D2 cost fixture. No timing labels."""

    slot: Slot
    queue_ms: int
    transition_ms: int

    def __post_init__(self) -> None:
        if type(self.slot) is not Slot or self.slot is Slot.BLOCKED:
            raise ValueError("unsupported slot")
        if any(type(x) is not int or x < 0 for x in (self.queue_ms, self.transition_ms)):
            raise ValueError("invalid latency")
        if (self.transition_ms > 0) != (self.slot in (Slot.LOADING, Slot.RELEASING)):
            raise ValueError("inconsistent transition")

    @property
    def in_domain(self) -> bool:
        return self.queue_ms <= 4000 and (not self.transition_ms or 100 <= self.transition_ms <= 4000)

    def nominal(self, key: str) -> int:
        if key not in (OFF, ON):
            raise ValueError("unsupported effort")
        cold = 4200 if self.slot in (Slot.EMPTY, Slot.RELEASING) else 0
        return (620 if key == OFF else 2220) + self.queue_ms + self.transition_ms + cold

    def features(self, key: str) -> tuple[float, ...]:
        return (1.0, float(key == ON), self.queue_ms / 1000, self.transition_ms / 1000,
                float(self.slot is Slot.LOADING), float(self.slot is Slot.EMPTY), float(self.slot is Slot.RELEASING))


@dataclass(frozen=True, slots=True)
class Sample:
    """Indivisible off/on pair. The split is assigned before fitting."""

    split: Split
    work: Workload
    off_ms: int
    on_ms: int

    def __post_init__(self) -> None:
        if type(self.split) is not Split or type(self.work) is not Workload:
            raise ValueError("invalid sample")
        if any(type(v) is not int or v <= 0 for v in (self.off_ms, self.on_ms)):
            raise ValueError("invalid observed duration")

    def residual(self, key: str) -> int:
        return (self.off_ms if key == OFF else self.on_ms) - self.work.nominal(key)


@dataclass(frozen=True, slots=True)
class Reserve:
    ms: int
    source: str


def _q95(values: list[int]) -> int:
    """Upper order statistic, without interpolating or clipping signed residuals."""
    rank = (95 * (len(values) + 1) + 99) // 100
    if rank > len(values):
        raise ValueError("insufficient calibration")
    return sorted(values)[rank - 1]


def _ridge(rows: tuple[Sample, ...]) -> tuple[float, ...] | None:
    x = np.asarray([s.work.features(k) for s in rows for k in (OFF, ON)])
    y = np.asarray([s.residual(k) for s in rows for k in (OFF, ON)], dtype=np.float64)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    try:
        coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    except np.linalg.LinAlgError:
        return None
    return tuple(map(float, coef)) if np.isfinite(coef).all() else None


def _predict(coef: tuple[float, ...], work: Workload, key: str) -> int | None:
    x = work.features(key)
    if len(coef) != len(x):
        return None
    value = sum(a * b for a, b in zip(x, coef, strict=True))
    if not math.isfinite(value) or abs(value) > work.nominal(key):
        return None
    return round(value)


@dataclass(frozen=True, slots=True)
class Calibration:
    coefficients: tuple[float, ...] | None
    quantiles: Mapping[tuple[Slot, str], int]
    corrections: Mapping[tuple[Slot, str], int]
    insufficient_fit: bool

    @classmethod
    def fit(cls, training: tuple[Sample, ...], calibration: tuple[Sample, ...]) -> Calibration:
        """Use only fit rows for Ridge and separate, paired calibration observations for tails."""
        seen = set()
        for partition, rows in ((Split.FIT, training), (Split.CALIBRATION, calibration)):
            for s in rows:
                if s.split is not partition or not s.work.in_domain or s.work in seen:
                    raise ValueError("wrong partition, unsupported or repeated workload")
                seen.add(s.work)
        insufficient_fit = len(training) < 64
        coef = None if insufficient_fit else _ridge(training)
        groups = {}
        corrections = {}
        for slot in Slot:
            members = [s for s in calibration if s.work.slot is slot]
            if len(members) < 32:
                continue
            for key in (OFF, ON):
                groups[slot, key] = _q95([s.residual(key) for s in members])
                if coef is not None:
                    errors = []
                    for s in members:
                        prediction = _predict(coef, s.work, key)
                        if prediction is None:
                            break  # Never silently discard a failed calibration point.
                        errors.append(s.residual(key) - prediction)
                    else:
                        corrections[slot, key] = _q95(errors)
        return cls(coef, MappingProxyType(groups), MappingProxyType(corrections), insufficient_fit)

    def reserve(self, method: Method, work: Workload, key: str) -> Reserve:
        """Return extra milliseconds, not a replacement for a host deadline or permission."""
        if type(method) is not Method or type(work) is not Workload:
            raise ValueError("invalid forecast request")
        nominal = work.nominal(key)
        proportional = (nominal + 9) // 10
        baseline = {Method.ZERO: 0, Method.FIXED: 250, Method.PROPORTIONAL: proportional,
                    Method.HYBRID: max(250, proportional)}
        if method in baseline:
            return Reserve(baseline[method], method.value)
        fallback = max(1000, (nominal + 3) // 4)
        group = work.slot, key
        if not work.in_domain:
            return Reserve(fallback, "out_of_domain")
        if group not in self.quantiles:
            return Reserve(fallback, "sparse_group")
        if method is Method.GROUP or self.insufficient_fit:
            return Reserve(max(0, self.quantiles[group]), "group_q95" if method is Method.GROUP else "group_fallback")
        if self.coefficients is None:
            return Reserve(fallback, "invalid_prediction")
        prediction = _predict(self.coefficients, work, key)
        if prediction is None or group not in self.corrections:
            return Reserve(fallback, "invalid_prediction")
        return Reserve(max(0, prediction + self.corrections[group]), method.value)

    def screen(self, decision: Decision, method: Method, work: Workload) -> frozenset[str]:
        """Shadow subset only. D3 already computed slack against both deadlines."""
        if decision.execution_authorized is not False:
            raise ValueError("expected offline advice")
        kept = set()
        for score in decision.scores:
            if score.path.total_ms != work.nominal(score.key):
                raise ValueError("expected matching D2 costs with zero experimental margin")
            if self.reserve(method, work, score.key).ms <= score.slack_ms:
                kept.add(score.key)
        return frozenset(kept)
