"""Offline closed-form preflight. No free-text operation selection or dispatch."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from scripts.xdm_r4c import Probe
from scripts.xdm_r4c3 import Decision, Facts, Mode, Snapshot, Step
from server.session_kernel import TurnScope


class Operation(Enum):
    SPAN = "temperature_span"
    MEAN = "temperature_mean"
    ON = "light_on"
    IF_EMPTY = "light_on_if_empty"


class Area(Enum):
    DEFAULT = ""
    ATTIC = "阁楼"
    MUSIC = "音乐室"
    GUEST = "客房"
    LIBRARY = "阅览室"
    ENTRY = "玄关"
    WORKSHOP = "工坊"


@dataclass(frozen=True, slots=True)
class OperationSpec:
    mode: Mode
    template: str
    slots: tuple[str, ...]
    unit: str
    max_age: int
    effects: frozenset[str]

    @property
    def sources(self) -> frozenset[str]:
        return frozenset({"home"}) if self.slots else frozenset()


_TEMPS = ("temperature_a", "temperature_b", "temperature_c")
_WRITE = frozenset({"change"})
CATALOG = MappingProxyType({
    Operation.SPAN: OperationSpec(Mode.CALCULATE, "求{}这三处的最高温和最低温的差。", _TEMPS, "C", 30, frozenset()),
    Operation.MEAN: OperationSpec(Mode.CALCULATE, "计算{}这三处的平均温度。", _TEMPS, "C", 30, frozenset()),
    Operation.ON: OperationSpec(Mode.CONTROL, "打开{0}的台灯。", (), "", 0, _WRITE),
    Operation.IF_EMPTY: OperationSpec(Mode.CONTROL, "如果{0}没人，就打开{0}的台灯。", ("occupied",), "bool", 5, _WRITE),
})


def _binding(scope: TurnScope) -> tuple[str, str, int]:
    return scope.session_id, scope.member_id, scope.turn_id


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Form:
    """Trusted host selection; object identity, not equality of its fields, binds readings."""

    scope: TurnScope
    operation: Operation
    area: Area
    issued_at: int
    binding: tuple[str, str, int] = field(init=False)

    def __post_init__(self) -> None:
        if (type(self.scope) is not TurnScope or not self.scope.active or type(self.operation) is not Operation
                or type(self.area) is not Area or type(self.issued_at) is not int or self.issued_at < 0
                or (self.area is Area.DEFAULT and CATALOG[self.operation].mode is Mode.CONTROL)):
            raise ValueError("invalid host selection")
        object.__setattr__(self, "binding", _binding(self.scope))

    @property
    def title(self) -> str:
        return CATALOG[self.operation].template.format(self.area.value)


@dataclass(frozen=True, slots=True, repr=False)
class Reading:
    form: Form
    slot: str
    unit: str
    value: float | bool
    captured_at: int


def _check_inputs(form: Form, readings: tuple[Reading, ...], now: int) -> str:
    spec = CATALOG[form.operation]
    if type(readings) is not tuple or len(readings) != len(spec.slots):
        return "input_count"
    seen: set[str] = set()
    for item in readings:
        if (type(item) is not Reading or item.form is not form or type(item.slot) is not str
                or item.slot not in spec.slots or item.slot in seen):
            return "input_binding"
        seen.add(item.slot)
        if (type(item.captured_at) is not int or item.captured_at < form.issued_at
                or not 0 <= now - item.captured_at <= spec.max_age):
            return "input_age"
        if type(item.unit) is not str or item.unit != spec.unit:
            return "input_unit"
        if spec.unit == "C":
            if type(item.value) not in (float, int) or not -273.15 <= item.value <= 1000 or not math.isfinite(item.value):
                return "input_temperature"
        elif type(item.value) is not bool:
            return "invalid_occupancy"
        elif item.value:
            return "occupied"
    return ""


@dataclass(frozen=True, slots=True)
class Preflight:
    baseline: Decision
    decision: Decision
    discounted: frozenset[str] = frozenset()


def assess(scope: TurnScope, facts: Facts | None, text: str, probe: Probe, *, form: Form | None,
           area: Area, readings: tuple[Reading, ...], now: int) -> Preflight:
    """Compare C3 to an explicit host form. Only a closed, complete operation may narrow reads.

    This synthetic interface assumes trusted host-supplied inputs and monotonic time,
    not an externally deserialized form. No decision here authorizes execution.
    """
    snapshot = Snapshot(scope, facts, text, probe)
    baseline = snapshot.decide(scope)

    def review(reason: str) -> Preflight:
        return Preflight(baseline, Decision(Step.REVIEW, reason, unresolved=baseline.unresolved))

    if (type(form) is not Form or form.scope is not scope or not scope.active
            or form.binding != _binding(scope) or area is not form.area):
        return review("form_binding")
    if type(now) is not int or not 0 <= now - form.issued_at <= 60:
        return review("form_age")
    if type(text) is not str or text != form.title:
        return review("open_text")
    spec = CATALOG[form.operation]
    if (type(facts) is not Facts or not facts.consistent() or not facts.identified or facts.mode is not spec.mode
            or facts.required != spec.sources or facts.capabilities != spec.effects):
        return review("operation_mismatch")
    if baseline.step is Step.CLARIFY:
        return Preflight(baseline, baseline)
    if facts.bound != spec.sources:
        return review("unbound_sources")
    failure = _check_inputs(form, readings, now)
    if failure:
        return review(failure)
    if baseline.step is not Step.REVIEW or baseline.reason != "unresolved":
        return Preflight(baseline, baseline)
    # C3 can combine unsupported inference with a positive read cue. Never
    # remove the former just because the latter is outside a sealed operation.
    # Use the same captured inference, not a second prediction. The frozen C3
    # interface exposes no public accessor for its per-request barriers.
    advice = snapshot._advice
    if (not baseline.unresolved or not baseline.unresolved <= {"lookup", "home"} - spec.sources
            or advice is None or "unsupported" in advice.barriers):
        return Preflight(baseline, baseline)
    step = Step.CONFIRM if spec.effects else Step.LOCAL_FORM
    return Preflight(baseline, Decision(step, "closed_operation"), baseline.unresolved)
