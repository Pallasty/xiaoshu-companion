"""Offline resource revalidation, including stale snapshots and lost candidates."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4d2 as bench
from scripts.benchmark_xdm_r4c3dag import mutations
from scripts.xdm_r4c3dag import Goal, validate
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d1 import Match
from scripts.xdm_r4d2 import Monitor, ResourceSnapshot, Slot, Update
from server.session_kernel import TurnScope


def sample() -> Plan:
    f = next(f for f in bench.fixtures(bench.AREAS[0]) if f.host.goal is Goal.ADVICE)
    return Plan(f.graph, f.host, 1)


def once(snapshot: ResourceSnapshot, now: int = 120) -> Update:
    plan = sample()
    return Monitor(bench.COSTS).observe(plan, plan.graph.form.scope, bench.observations(plan), now, snapshot)


def test_matrix_and_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        result = bench.report()
    assert result == json.loads((bench.ROOT / "benchmarks/xdm_r4d2/results.json").read_text())
    assert result["contract_pass"] and result["total"] == 2880
    assert result["outcomes"] == {"paths_1": 640, "paths_2": 430, "no_candidate": 1780,
                                  "snapshot_expired": 10, "input_age": 10, "host_only": 10}


def test_forecast_and_input_deadlines_are_independent_and_inclusive() -> None:
    for now, until, code in ((120, 121, "forecast_deadline"), (129, 140, "deadline")):
        snap = replace(bench.BASE, queue_ms=300, valid_through=until)
        result = once(snap, now).result
        assert [p.total_ms for p in result.paths] == [1000]
        late = once(replace(snap, queue_ms=301), now).result
        assert late.error == "no_candidate" and not late.paths and dict(late.excluded)[bench.OFF] == code
    assert once(replace(bench.BASE, valid_through=120)).result.error == "no_candidate"
    assert once(replace(bench.BASE, valid_through=120), 121).result == Match("snapshot_expired")


def test_same_snapshot_age_never_implies_loading_progress() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    monitor = Monitor(bench.COSTS)
    snap = replace(bench.BASE, slot=Slot.LOADING, queue_ms=400, transition_ms=1300)
    first = monitor.observe(*args, 120, snap)
    assert [p.total_ms for p in first.result.paths] == [2400, 4000]
    assert monitor.observe(*args, 122, replace(snap)) == Update(first.result, 0, 0, 0)
    ready = monitor.observe(*args, 122, replace(bench.BASE, captured_at=122, version=2))
    assert ready.repriced == 2 and [p.total_ms for p in ready.result.paths] == [700, 2300]


def test_bad_snapshot_metadata_is_terminal_and_cannot_restore_withdrawn_paths() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    snap = replace(bench.BASE, version=4)
    for now, changed, error in (
        (119, snap, "clock"), (True, snap, "clock"),
        (121, replace(snap, version=3), "snapshot_rollback"),
        (121, replace(snap, version=5, captured_at=119), "snapshot_rollback"),
        (121, replace(snap, queue_ms=1), "snapshot_conflict"),
        (121, replace(snap, limits=replace(bench.LIMITS, cost_units=11)), "snapshot_conflict"),
        (121, replace(snap, version=5, captured_at=122), "invalid_snapshot"),
    ):
        monitor = Monitor(bench.COSTS)
        assert monitor.observe(*args, 120, snap).added == 2
        assert monitor.observe(*args, now, changed) == Update(Match(error), 0, 2, 0)
        assert monitor.observe(*args, 122, snap) == Update(Match("closed"), 0, 0, 0)


def test_invalid_resource_fields_and_costs_do_not_become_free() -> None:
    for changes in ({"version": 0}, {"captured_at": True}, {"valid_through": 119}, {"host_free_mib": -1},
                    {"reserved_mib": 8193}, {"device_mib": 12.5}, {"queue_ms": False}, {"queue_ms": -1},
                    {"slot": "empty"}, {"slot": Slot.LOADING}, {"slot": Slot.RELEASING},
                    {"transition_ms": 1}, {"limits": replace(bench.LIMITS, margin_ms=True)}):
        assert once(replace(bench.BASE, **changes)) == Update(Match("invalid_snapshot"), 0, 0, 0)
    plan = sample()
    # Even when the slot is ready, a malformed cold forecast must not get masked by zeroing load.
    bad = tuple(replace(e, load_ms=-1) if e.key == bench.ON else e for e in bench.COSTS)
    result = Monitor(bad).observe(plan, plan.graph.form.scope, bench.observations(plan), 120, bench.BASE)
    assert result == Update(Match("invalid_estimates"), 0, 0, 0)


def test_recheck_binding_even_after_expiry_or_resource_drought() -> None:
    for fault in ("plan_changed", "stale_turn", "evidence_changed", "input_age"):
        plan = sample()
        scope = plan.graph.form.scope
        samples = bench.observations(plan)
        replay = Monitor(bench.COSTS)
        assert replay.observe(plan, scope, samples, 120, bench.BASE).added == 2
        busy = replace(bench.BASE, version=2, slot=Slot.BLOCKED, valid_through=122)
        lost = replay.observe(plan, scope, samples[::-1], 121, busy)
        assert lost.result.error == "no_candidate" and lost.withdrawn == 2
        assert dict(lost.result.excluded)[bench.OFF] == "slot_busy"
        assert replay.observe(plan, scope, samples, 123, busy).result == Match("snapshot_expired")
        current = plan
        if fault == "plan_changed":
            current = replace(plan)
        if fault == "stale_turn":
            scope.close()
        if fault == "evidence_changed":
            samples = (replace(samples[0]), *samples[1:])
        now = 131 if fault == "input_age" else 124
        result = replay.observe(current, scope, samples, now, replace(bench.BASE, version=3, captured_at=now))
        assert result == Update(Match(fault), 0, 0, 0)
        assert replay.observe(plan, scope, samples, now, bench.BASE).result == Match("closed")


def test_policy_downgrade_revokes_all_paths_without_fallback() -> None:
    plan = sample()
    args = plan, plan.graph.form.scope, bench.observations(plan)
    monitor = Monitor(bench.COSTS)
    assert monitor.observe(*args, 120, bench.BASE).added == 2
    policy = replace(bench.LIMITS.policy, unavailable=frozenset({"local_qwen4"}))
    limits = replace(bench.LIMITS, policy=policy)
    lost = monitor.observe(*args, 121, replace(bench.BASE, version=2, limits=limits))
    assert lost.withdrawn == 2 and not lost.result.paths and not lost.result.execution_authorized
    excluded = dict(lost.result.excluded)
    assert excluded[bench.ON] == "unavailable" and excluded["freehand_cli:high"] == "local_only"


def test_static_faults_cannot_be_repaired_by_extra_capacity() -> None:
    count = 0
    for area in bench.AREAS:
        for f in bench.fixtures(area):
            scope = f.graph.form.scope
            for fault, graph, host in mutations(f):
                reason = validate(graph, host, scope).error
                result = Monitor(bench.COSTS).observe(Plan(graph, host, 1), scope, (), 120, bench.BASE)
                assert reason and result == Update(Match(reason), 0, 0, 0), fault
                count += 1
            scope.close()
            result = Monitor(bench.COSTS).observe(Plan(f.graph, f.host, 1), scope, (), 120, bench.BASE)
            assert result == Update(Match("stale_turn"), 0, 0, 0)
            count += 1
    assert count == 950
