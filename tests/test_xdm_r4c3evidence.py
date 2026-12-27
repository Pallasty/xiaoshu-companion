"""Replay host changes without network, devices, model calls or dispatch."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4c3evidence as bench
from scripts.benchmark_xdm_r4c3dag import mutations
from scripts.xdm_r4c3c import Area, Operation
from scripts.xdm_r4c3dag import Goal, Kind, validate
from scripts.xdm_r4c3evidence import Derived, Event, Outcome, Plan, Replay, Request
from server.session_kernel import TurnScope


def sample(op: Operation = Operation.IF_EMPTY, goal: Goal = Goal.DEVICE) -> Plan:
    f = next(f for f in bench.fixtures(Area.GUEST) if f.graph.form.operation is op and f.host.goal is goal)
    return Plan(f.graph, f.host, 1)


def test_frozen_traces_and_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        report = bench.report()
    expected = json.loads((bench.ROOT / "benchmarks/xdm_r4c3evidence/results.json").read_text())
    assert report == expected and report["contract_pass"] and report["timelines"] == 440
    assert report["terminals"] == {"host_review": 150, "value": 10, "advice_input": 10,
                                    "input_age": 80, "form_age": 60, "stale_turn": 60,
                                    "plan_changed": 40, "occupied": 10, "evidence_changed": 10,
                                    "input_count": 10}
    with pytest.raises(ValueError, match="execution_authorized"):
        replace(Outcome("host_review"), execution_authorized=True)


@pytest.mark.parametrize("op, expected", [(Operation.SPAN, 8.5), (Operation.MEAN, 1.5)])
def test_lineage_uses_edges_not_names_or_order(op: Operation, expected: float) -> None:
    base = sample(op, Goal.ADVICE)
    g = base.graph
    names = {node.name: f"n{i}" for i, node in enumerate(g.nodes)}
    plan = replace(base, graph=replace(g, output=names[g.output],
                   nodes=tuple(replace(n, name=names[n.name]) for n in reversed(g.nodes)),
                   edges=tuple(replace(e, source=names[e.source], target=names[e.target]) for e in g.edges[::-1])))
    assert plan.graph.nodes[0].kind is Kind.LOCAL_ADVICE
    inputs = tuple(replace(s, reading=replace(s.reading, value=v))
                   for s, v in zip(bench.observations(plan), (5.5, 2, -3), strict=True))
    for order in permutations(inputs):
        run = Replay()
        scope = g.form.scope
        assert run.advance(Event.START, plan, scope, order, 111) == Outcome("computed")
        assert run.advance(Event.CHECK, plan, scope, inputs, 129) == Outcome("computed")
        result = run.advance(Event.FINISH, plan, scope, order[::-1], 130)
        assert result == Outcome("advice_input", result=Derived("n3", "value", expected, "C", inputs[::-1]))
        assert result.result.valid_through == 130
        assert run.advance(Event.FINISH, plan, scope, order, 130) == Outcome("rejected", "closed")


def test_form_caps_late_sample_deadline() -> None:
    plan = sample()
    scope = plan.graph.form.scope
    source, = bench.observations(plan)
    late = replace(source, reading=replace(source.reading, captured_at=159))
    run = Replay()
    req = run.advance(Event.START, plan, scope, (late,), 159).request
    assert req.plan is plan and req.guard == Derived("empty", "guard", True, "bool", (late,))
    assert req.guard.valid_through == 160
    assert run.advance(Event.ACCEPT, plan, scope, (late,), 160, answer_to=req) == Outcome("confirmed")
    assert run.advance(Event.FINISH, plan, scope, (late,), 161) == Outcome("rejected", "form_age")


def test_no_confirmation_transfer_between_sessions_or_copies() -> None:
    plan = sample(Operation.ON)
    scope = plan.graph.form.scope
    first = Replay().advance(Event.START, plan, scope, (), 101).request
    for wrong in (None, first, replace(first), Request(plan, None, 101)):
        run = Replay()
        own = run.advance(Event.START, plan, scope, (), 101).request
        assert own is not None and wrong is not own
        assert run.advance(Event.ACCEPT, plan, scope, (), 102, answer_to=wrong) == Outcome(
            "rejected", "confirmation_binding")
        assert run.advance(Event.ACCEPT, plan, scope, (), 103, answer_to=own) == Outcome("rejected", "closed")


def test_answer_cannot_be_reused_or_skip_confirmation() -> None:
    plan = sample(Operation.ON)
    scope = plan.graph.form.scope
    for event, reason in ((Event.DECLINE, "declined"), (Event.FINISH, "event_order"),
                          (Event.START, "event_order"), (Event.CHECK, "unexpected_answer"),
                          (Event.ACCEPT, "confirmation_binding")):
        run = Replay()
        req = run.advance(Event.START, plan, scope, (), 101).request
        if event is Event.ACCEPT:
            assert run.advance(event, plan, scope, (), 102, answer_to=req) == Outcome("confirmed")
        answer = None if event in (Event.FINISH, Event.START) else req
        assert run.advance(event, plan, scope, (), 103, answer_to=answer) == Outcome("rejected", reason)
        assert run.advance(Event.FINISH, plan, scope, (), 104) == Outcome("rejected", "closed")


def test_guard_expiry_and_earlier_observed_change_are_terminal() -> None:
    plan = sample()
    scope = plan.graph.form.scope
    samples = bench.observations(plan)
    sensor, = samples
    for changed, now, error in (((replace(sensor),), 103, "evidence_changed"),
                                ((replace(sensor, reading=replace(sensor.reading, value=True)),), 103, "occupied"),
                                (samples, 106, "input_age")):
        run = Replay()
        request = run.advance(Event.START, plan, scope, samples, 102).request
        assert run.advance(Event.CHECK, plan, scope, changed, now) == Outcome("rejected", error)
        assert run.advance(Event.ACCEPT, plan, scope, samples, now, answer_to=request) == Outcome("rejected", "closed")


def test_binding_even_for_structurally_identical_snapshots() -> None:
    plan = sample()
    scope = plan.graph.form.scope
    samples = bench.observations(plan)
    sensor, = samples
    for changed, code in ((replace(sensor, plan=replace(plan)), "evidence_binding"),
                          (replace(sensor, node="empty"), "evidence_binding"),
                          (replace(sensor, reading=replace(sensor.reading, form=replace(plan.graph.form))), "input_binding")):
        assert Replay().advance(Event.START, plan, scope, (changed,), 102) == Outcome("rejected", code)
    run = Replay()
    req = run.advance(Event.START, plan, scope, samples, 101).request
    assert run.advance(Event.ACCEPT, replace(plan), scope, samples, 102, answer_to=req) == Outcome(
        "rejected", "plan_changed")


def test_rejects_bad_sensor_or_clock_before_asking() -> None:
    plan = sample()
    scope = plan.graph.form.scope
    s, = bench.observations(plan)
    for reading, code in ((replace(s.reading, captured_at=99), "input_age"),
                          (replace(s.reading, captured_at=103), "input_age"),
                          (replace(s.reading, captured_at=True), "input_age"),
                          (replace(s.reading, unit="C"), "input_unit"),
                          (replace(s.reading, value=0), "invalid_occupancy"),
                          (replace(s.reading, value=True), "occupied")):
        assert Replay().advance(Event.START, plan, scope, (replace(s, reading=reading),), 102) == Outcome(
            "rejected", code)
    for now in (True, -1, 101, 102.0):
        run = Replay()
        req = run.advance(Event.START, plan, scope, (s,), 102).request
        assert run.advance(Event.ACCEPT, plan, scope, (s,), now, answer_to=req) == Outcome("rejected", "clock")


def test_numeric_binding_and_values() -> None:
    plan = sample(Operation.MEAN, Goal.VALUE)
    scope = plan.graph.form.scope
    a, b, c = bench.observations(plan)
    for value in (True, float("nan"), float("inf"), -274, 1001):
        bad = replace(a, reading=replace(a.reading, value=value))
        assert Replay().advance(Event.START, plan, scope, (bad, b, c), 103) == Outcome("rejected", "input_temperature")
    assert Replay().advance(Event.START, plan, scope, (a, a, c), 103) == Outcome("rejected", "input_binding")
    assert Replay().advance(Event.START, plan, scope, (replace(a, node=b.node), b, c), 103) == Outcome(
        "rejected", "evidence_binding")


def test_runtime_preserves_all_static_rejections_before_reading_samples() -> None:
    count = 0
    for area in bench.AREAS:
        for f in bench.fixtures(area):
            scope = f.graph.form.scope
            for fault, graph, host in mutations(f):
                reason = validate(graph, host, scope).error
                result = Replay().advance(Event.START, Plan(graph, host, 1), scope, (), 102)
                assert reason and result == Outcome("rejected", reason), fault
                count += 1
            scope.close()
            result = Replay().advance(Event.START, Plan(f.graph, f.host, 1), scope, (), 102)
            assert result == Outcome("rejected", "stale_turn")
            count += 1
    assert count == 950


def test_version_must_be_a_positive_integer() -> None:
    plan = sample()
    for version in (True, 0, -1, 1.0):
        result = Replay().advance(Event.START, replace(plan, version=version), plan.graph.form.scope, (), 101)
        assert result == Outcome("rejected", "invalid_plan")
