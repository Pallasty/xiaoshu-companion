"""Offline, single-owner evidence replay. No I/O, model, authorization or dispatch."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from scripts.xdm_r4c3c import CATALOG, Reading, _check_inputs
from scripts.xdm_r4c3dag import Contract, Goal, Kind, TaskGraph, validate
from server.session_kernel import TurnScope

_FORM_AGE = 60  # Same inclusive seconds as C3C assess().


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """Fresh host snapshot per revision; even an equal reconstruction is distinct."""

    graph: TaskGraph
    host: Contract
    version: int


@dataclass(frozen=True, slots=True, eq=False)
class Evidence:
    """One sample instance. Its reading slot identifies the input's typed output."""

    plan: Plan
    node: str
    reading: Reading

    @property
    def valid_through(self) -> int:
        form = self.reading.form
        return min(form.issued_at + _FORM_AGE, self.reading.captured_at + CATALOG[form.operation].max_age)


@dataclass(frozen=True, slots=True)
class Derived:
    node: str
    port: str
    value: float | bool
    unit: str
    parents: tuple[Evidence, ...]

    @property
    def valid_through(self) -> int:
        return min(parent.valid_through for parent in self.parents)


@dataclass(frozen=True, slots=True, eq=False)
class Request:
    """In-memory correlation for a simulated answer, not a credential."""

    plan: Plan
    guard: Derived | None
    asked_at: int


class Event(Enum):
    START = "start"
    CHECK = "check"
    ACCEPT = "accept"
    DECLINE = "decline"
    FINISH = "finish"


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str
    error: str = ""
    request: Request | None = None
    result: Derived | None = None
    execution_authorized: bool = field(default=False, init=False)


def _check_samples(plan: Plan, samples: tuple[Evidence, ...], now: int) -> str:
    form = plan.graph.form
    if type(samples) is not tuple or len(samples) != len(plan.host.sources):
        return "input_count"
    nodes = {n.slot: n.name for n in plan.graph.nodes if n.kind is Kind.INPUT}
    for sample in samples:
        if (type(sample) is not Evidence or sample.plan is not plan or type(sample.node) is not str
                or type(sample.reading) is not Reading or type(sample.reading.slot) is not str
                or nodes.get(sample.reading.slot) != sample.node):
            return "evidence_binding"
    # Reuse the frozen input rules, including duplicate slots, time and occupancy.
    return _check_inputs(form, tuple(s.reading for s in samples), now)


def _derive(graph: TaskGraph, samples: tuple[Evidence, ...]) -> Derived | None:
    """The validated closed graphs have at most one deterministic transform."""
    if not samples:  # Direct ON has no condition.
        return None
    transform = next(n for n in graph.nodes if n.kind in (Kind.CHECK_EMPTY, Kind.SPAN, Kind.MEAN))
    by_node = {s.node: s for s in samples}
    edges = sorted((e for e in graph.edges if e.target == transform.name), key=lambda e: e.port)
    parents = tuple(by_node[e.source] for e in edges)
    if transform.kind is Kind.CHECK_EMPTY:
        return Derived(transform.name, "guard", not parents[0].reading.value, "bool", parents)
    values = [s.reading.value for s in parents]
    value = max(values) - min(values) if transform.kind is Kind.SPAN else math.fsum(values) / len(values)
    return Derived(transform.name, "value", value, "C", parents)


class Replay:
    """Single-use timeline. Host supplies *current* state at every observed transition.

    The host must report changes, including transient ones. This object neither polls
    the environment nor verifies who supplied an answer. A rejection is terminal.
    """

    def __init__(self) -> None:
        self._phase = "new"
        self._time = -1
        self._plan: Plan | None = None
        self._samples: frozenset[Evidence] = frozenset()
        self._request: Request | None = None
        self._derived: Derived | None = None

    def _reject(self, error: str) -> Outcome:
        self._phase = "closed"
        return Outcome("rejected", error)

    def advance(self, event: Event, plan: Plan, scope: TurnScope, samples: tuple[Evidence, ...],
                now: int, *, answer_to: Request | None = None) -> Outcome:
        """Recheck the snapshot before accepting any event, including FINISH."""
        if self._phase == "closed":
            return self._reject("closed")
        if type(now) is not int or now < 0 or now < self._time:
            return self._reject("clock")
        if type(plan) is not Plan or type(plan.version) is not int or plan.version < 1:
            return self._reject("invalid_plan")
        if self._plan is not None and self._plan is not plan:
            return self._reject("plan_changed")
        static = validate(plan.graph, plan.host, scope)
        if not static.valid:
            return self._reject(static.error)
        if not 0 <= now - plan.graph.form.issued_at <= _FORM_AGE:
            return self._reject("form_age")
        problem = _check_samples(plan, samples, now)
        if problem:
            return self._reject(problem)
        if self._plan is not None and self._samples != frozenset(samples):
            return self._reject("evidence_changed")
        self._time = now

        if event is Event.ACCEPT or event is Event.DECLINE:
            if self._phase != "waiting" or answer_to is not self._request:
                return self._reject("confirmation_binding")
            if event is Event.DECLINE:
                return self._reject("declined")
            self._phase = "confirmed"
            return Outcome(self._phase)
        if answer_to is not None:
            return self._reject("unexpected_answer")
        if self._phase == "new":
            if event is not Event.START:
                return self._reject("event_order")
            self._plan = plan
            self._samples = frozenset(samples)
            self._derived = _derive(plan.graph, samples)
            if plan.host.goal is Goal.DEVICE:
                self._request = Request(plan, self._derived, now)
                self._phase = "waiting"
            else:
                self._phase = "computed"
            return Outcome(self._phase, request=self._request)
        if event is Event.CHECK:
            return Outcome(self._phase)
        if event is not Event.FINISH or self._phase == "waiting":
            return self._reject("event_order")
        self._phase = "closed"
        if plan.host.goal is Goal.DEVICE:
            return Outcome("host_review")
        status = "advice_input" if plan.host.goal is Goal.ADVICE else "value"
        return Outcome(status, result=self._derived)
