"""Offline scoring invariants, state transitions and failures through the D2 gate."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4d3 as bench
from scripts.benchmark_xdm_r4c3dag import mutations
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal, validate
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d2 import ResourceSnapshot, Slot
from scripts.xdm_r4d2d import OFF, ON
from scripts.xdm_r4d3 import Advisor, Decision, Phase, Quality, Weights
from server.session_kernel import TurnScope

BASE = bench._zero_margin(bench.BASE)


def sample() -> Plan:
    return bench.prior._plan(Operation.MEAN)


def initial(quality: Quality, frame: ResourceSnapshot = BASE, weights: Weights = Weights()) -> Decision:
    plan = sample()
    return Advisor(bench.COSTS, quality, weights).observe(
        plan, plan.graph.form.scope, bench.observations(plan), 120, frame)


def test_frozen_experiment_and_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        result = bench.report()
    assert result["contract_pass"] and result == json.loads(
        (bench.ROOT / "benchmarks/xdm_r4d3/results.json").read_text())
    assert result["boundaries"]["ties"] == 40
    assert result["boundaries"]["missing_quality"] == 180
    assert result["lifecycle"]["interruptions"]["two_frames"]["switches"] == 4
    assert result["lifecycle"]["queue"]["phased"]["switches"] == 1
    with pytest.raises(ValueError, match="execution_authorized"):
        replace(initial(Quality()), execution_authorized=True)


def test_missing_and_zero_quality_are_distinct() -> None:
    for missing in (Quality(), Quality(0, None), Quality(None, 1000)):
        result = initial(missing)
        assert result.choice == OFF and all(s.quality_points is None for s in result.scores)
        assert [s.utility for s in result.scores] == [-1120, -3220]
    measured = initial(Quality(0, 0))
    assert all(s.quality_points == 0 for s in measured.scores)
    assert initial(Quality(500, 710)).choice == OFF
    assert initial(Quality(500, 711)).choice == ON
    assert initial(bench.STRONG, weights=Weights(quality=0)).choice == OFF


def test_slack_respects_both_deadlines_and_no_margin_double_charge() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    for now, end in ((120, 123), (127, 140)):
        result = Advisor(bench.COSTS, bench.STRONG).observe(*args, now, replace(bench.BASE, valid_through=end))
        on, off = result.scores
        assert (on.key, on.quality_points, on.latency_penalty, on.cost_penalty) == (ON, 10000, 2300, 1000)
        assert (on.slack_ms, on.deadline_penalty, on.utility) == (700, 600, 6100)
        assert (off.slack_ms, off.deadline_penalty, off.utility) == (2300, 0, 3800)
    assert initial(Quality(500, 754), replace(BASE, valid_through=123)).choice == OFF


def test_switch_charge_tie_and_forced_withdrawal() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan), 120
    advisor = Advisor(bench.COSTS, Quality(500, 740))
    assert advisor.observe(*args, replace(BASE, reserved_mib=1)).choice == OFF
    tie = advisor.observe(*args, replace(BASE, version=2))
    assert tie.choice == tie.preferred == OFF
    assert tie.scores[0].utility == tie.scores[1].utility and tie.scores[1].switch_penalty == 300
    forced = advisor.observe(*args, replace(BASE, version=3, limits=replace(BASE.limits, required_tokens=5000)))
    assert forced.choice == ON and forced.scores[0].switch_penalty == 0
    assert forced.reason == "prior_withdrawn"
    # With on incumbent, the same switching penalty must favor staying on at a tie.
    advisor = Advisor(bench.COSTS, Quality(500, 680))
    assert advisor.observe(*args, replace(BASE, limits=replace(BASE.limits, required_tokens=5000))).choice == ON
    tie = advisor.observe(*args, replace(BASE, version=2))
    assert tie.preferred == tie.choice == ON and tie.scores[0].utility == tie.scores[1].utility


def test_duplicate_snapshot_does_not_count_twice_and_gap_forgets_prior() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    advisor = Advisor(bench.COSTS, bench.STRONG)
    assert advisor.observe(*args, 120, replace(BASE, reserved_mib=1)).choice == OFF
    for now in (120, 120, 121):
        result = advisor.observe(*args, now, replace(BASE, version=2))
        assert result.preferred == ON and result.choice == OFF and result.reason == "await_fresh_win"
    assert advisor.observe(*args, 122, replace(BASE, version=3, valid_through=125)).choice == ON
    gap = advisor.observe(*args, 126, replace(BASE, version=3, valid_through=125))
    assert gap == Decision(Phase.INTERRUPTED, "snapshot_expired")
    recovered = advisor.observe(*args, 129, replace(BASE, version=4, captured_at=129))
    assert recovered.phase is Phase.RECOVERING and recovered.choice == OFF
    assert recovered.scores[0].switch_penalty == 0


def test_exhaustive_five_frame_streams_follow_current_eligibility() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    variants = {(): replace(BASE, slot=Slot.BLOCKED), (OFF,): replace(BASE, reserved_mib=1),
                (ON,): replace(BASE, limits=replace(BASE.limits, required_tokens=5000)), (OFF, ON): BASE}
    for stream in product(variants, repeat=5):
        advisor = Advisor(bench.COSTS, bench.STRONG)
        previous = None
        for i, options in enumerate(stream):
            tick = replace(variants[options], version=i + 1, captured_at=120 + i)
            decision = advisor.observe(*args, 120 + i, tick)
            assert {s.key for s in decision.scores} == set(options)
            if len(options) < 2:
                assert decision.choice == next(iter(options), None)
            else:
                pending = previous == OFF and stream[i - 1] != (OFF, ON)
                assert decision.choice == (OFF if pending else ON)
            previous = decision.choice


def test_closed_is_terminal_even_after_resource_recovery() -> None:
    for fault in ("stale_turn", "plan_changed", "evidence_changed", "snapshot_conflict", "input_age"):
        plan = sample()
        scope = plan.graph.form.scope
        samples = bench.observations(plan)
        advisor = Advisor(bench.COSTS, bench.STRONG)
        assert advisor.observe(plan, scope, samples, 120, BASE).choice == ON
        if fault == "stale_turn":
            scope.close()
        current = replace(plan) if fault == "plan_changed" else plan
        readings = (replace(samples[0]), *samples[1:]) if fault == "evidence_changed" else samples
        frame = replace(BASE, queue_ms=1) if fault == "snapshot_conflict" else BASE
        now = 131 if fault == "input_age" else 121
        assert advisor.observe(current, scope, readings, now, frame) == Decision(Phase.CLOSED, fault)
        assert advisor.observe(plan, scope, samples, now, BASE) == Decision(Phase.CLOSED, "closed")


def test_score_cannot_override_manual_lock_or_open_other_operations() -> None:
    policy = replace(BASE.limits.policy, backend="freehand_cli")
    locked = replace(BASE, limits=replace(BASE.limits, policy=policy))
    assert initial(bench.STRONG, locked) == Decision(Phase.INTERRUPTED, "no_candidate")
    for f in bench.fixtures(bench.AREAS[0]):
        if f.host.goal is Goal.ADVICE:
            continue
        plan = Plan(f.graph, f.host, 1)
        result = Advisor(bench.COSTS, bench.STRONG).observe(plan, f.graph.form.scope, bench.observations(plan), 120, BASE)
        assert result == Decision(Phase.CLOSED, "host_only" if f.host.goal is Goal.DEVICE else "not_advice")


def test_malformed_forecasts_and_weights_rejected() -> None:
    for invalid in (-1, True, 0.5, 1001):
        with pytest.raises(ValueError):
            Quality(200, invalid)
    for invalid in (-1, True, float("nan")):
        with pytest.raises(ValueError):
            Weights(switch=invalid)


def test_high_quality_never_overrides_static_faults() -> None:
    count = 0
    for area in bench.AREAS:
        for f in bench.fixtures(area):
            scope = f.graph.form.scope
            for fault, graph, host in mutations(f):
                reason = validate(graph, host, scope).error
                advisor = Advisor(bench.COSTS, Quality(0, 1000))
                result = advisor.observe(Plan(graph, host, 1), scope, (), 120, BASE)
                assert reason and result == Decision(Phase.CLOSED, reason), fault
                count += 1
            scope.close()
            result = Advisor(bench.COSTS).observe(Plan(f.graph, f.host, 1), scope, (), 120, BASE)
            assert result == Decision(Phase.CLOSED, "stale_turn")
            count += 1
    assert count == 950
