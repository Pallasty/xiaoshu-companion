"""Read-only profile and path properties. No credentials, models or device calls."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4d1 as bench
from scripts.benchmark_xdm_r4c3dag import mutations
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal, validate
from scripts.xdm_r4c3evidence import Plan, Replay
from scripts.xdm_r4d1 import CATALOG, Estimate, Interface, Limits, Match, Path, match
from server.session_kernel import TurnScope
from server.xacr import CAPABILITIES, recommend


def sample(op: Operation = Operation.SPAN, goal: Goal = Goal.ADVICE) -> Plan:
    f = next(f for f in bench.fixtures(bench.AREAS[0]) if f.host.goal is goal and f.graph.form.operation is op)
    return Plan(f.graph, f.host, 1)


def run(plan: Plan, now: int = 127, limits: Limits = bench.LIMITS,
        estimates: tuple[Estimate, ...] = bench.ESTIMATES) -> Match:
    return match(plan, plan.graph.form.scope, bench.observations(plan), now, limits, estimates)


def test_matrix_without_dispatch_or_authorization() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        result = bench.report()
    assert result == json.loads((bench.ROOT / "benchmarks/xdm_r4d1/results.json").read_text())
    assert result["contract_pass"] and result["total"] == 790
    assert result["outcomes"] == {"paths_1": 390, "paths_2": 280, "no_candidate": 90,
                                  "input_age": 20, "host_only": 10}
    with pytest.raises(ValueError, match="execution_authorized"):
        replace(run(sample()), execution_authorized=True)


def test_closed_catalog_inherits_adapter_efforts_but_not_permissions() -> None:
    assert len(CATALOG) == len({p.key for p in CATALOG}) == 20
    for name, adapter in CAPABILITIES.items():
        profiles = [p for p in CATALOG if p.backend == name]
        assert tuple(p.effort for p in profiles) == (adapter.efforts or ("",))
        assert all(p.remote is adapter.remote for p in profiles)
    assert {p.key for p in CATALOG if p.interface is Interface.DECISION} == {"ridge", "qwen4_shallow"}
    # Even with all profiles free and instantaneous, only two private generation options.
    estimates = tuple(Estimate(p.key, 0, 0, 0, 0, 0, 0, 99999) for p in CATALOG)
    result = run(sample(), estimates=estimates)
    assert [p.bindings[-1][1] for p in result.paths] == list(bench.BOTH)
    exclusions = dict(result.excluded)
    for p in CATALOG:
        if p.remote:
            assert exclusions[p.key] == "local_only"
        if p.research_only:
            assert exclusions[p.key] == "research_only"


def test_private_aggregate_is_not_a_new_tool_request() -> None:
    p = bench.LIMITS.policy
    assert not p.private and not p.lookup_allowed
    assert recommend("", p, intent="home").reason == "tools_denied"
    with patch("scripts.xdm_r4d1.recommend", wraps=recommend) as call:
        assert len(run(sample()).paths) == 2
        call.assert_called_once_with("", replace(p, private=True))
    assert not p.lookup_allowed and not p.private


def test_locks_no_fallback_and_compute_does_not_require_a_model() -> None:
    for name in CAPABILITIES:
        limits = replace(bench.LIMITS, policy=replace(bench.LIMITS.policy, backend=name))
        assert bool(run(sample(), limits=limits).paths) == (name == "local_qwen4")
        with patch("scripts.xdm_r4d1.recommend", side_effect=AssertionError):
            numeric = run(sample(Operation.MEAN, Goal.VALUE), limits=limits)
            assert numeric.paths == (Path((("aggregate", "mean"),), 100, 64, 1),)
    missing = run(sample(), estimates=bench.ESTIMATES[:2])
    assert missing.error == "no_candidate" and not missing.paths
    assert dict(missing.excluded)[bench.OFF] == "unmeasured"


def test_serial_path_charges_each_stage_and_reserves_margin_once() -> None:
    plan = sample()
    result = run(plan)
    assert result.paths == (
        Path((("aggregate", "span"), ("advice", bench.OFF)), 1000, 4096, 5),
        Path((("aggregate", "span"), ("advice", bench.ON)), 3000, 8192, 10),
    )
    late = run(plan, 129)
    assert late.paths == result.paths[:1] and dict(late.excluded)[bench.ON] == "deadline"
    # At 130 the samples are valid but no positive-time path fits.
    assert run(plan, 130) == Match("no_candidate", excluded=(("span", "deadline"),))
    assert run(plan, 131) == Match("input_age")
    for key, value, error in (("memory_mib", 4095, "memory"), ("required_tokens", 8193, "context"),
                              ("cost_units", 4, "cost")):
        blocked = run(plan, limits=replace(bench.LIMITS, **{key: value}))
        assert not blocked.paths and {dict(blocked.excluded)[k] for k in bench.BOTH} == {error}


def test_node_names_and_order_are_not_routing_features() -> None:
    base = sample(Operation.MEAN)
    g = base.graph
    names = {n.name: f"v{i}" for i, n in enumerate(g.nodes)}
    renamed = replace(g, output=names[g.output],
                      nodes=tuple(replace(n, name=names[n.name]) for n in g.nodes[::-1]),
                      edges=tuple(replace(e, source=names[e.source], target=names[e.target]) for e in g.edges[::-1]))
    plan = replace(base, graph=renamed)
    expected = run(base)
    paths = tuple(replace(p, bindings=tuple((names[node], key) for node, key in p.bindings)) for p in expected.paths)
    for order in permutations(bench.observations(plan)):
        result = match(plan, g.form.scope, order, 127, bench.LIMITS, bench.ESTIMATES[::-1])
        assert result == replace(expected, paths=paths)


def test_recheck_uses_earliest_evidence_not_fixture_deadline() -> None:
    plan = sample()
    scope = plan.graph.form.scope
    observations = bench.observations(plan)
    later = tuple(replace(s, reading=replace(s.reading, captured_at=159)) for s in observations)
    # Samples would allow 189, but the form expires at 160.
    assert len(match(plan, scope, later, 159, bench.LIMITS, bench.ESTIMATES).paths) == 1
    assert match(plan, scope, later, 161, bench.LIMITS, bench.ESTIMATES) == Match("form_age")
    assert match(replace(plan), scope, observations, 127, bench.LIMITS, bench.ESTIMATES) == Match("evidence_binding")
    assert match(plan, scope, observations[:-1], 127, bench.LIMITS, bench.ESTIMATES) == Match("input_count")
    scope.close()
    assert run(plan) == Match("stale_turn")


def test_device_graph_never_starts_replay_or_offers_partial_matches() -> None:
    with patch.object(Replay, "advance", side_effect=AssertionError):
        for op in (Operation.ON, Operation.IF_EMPTY):
            assert run(sample(op, Goal.DEVICE)) == Match("host_only")


def test_invalid_estimates_fail_closed_even_for_unused_profiles() -> None:
    first, *rest = bench.ESTIMATES
    for invalid in (replace(first, queue_ms=True), replace(first, compute_ms=-1), replace(first, key="unknown"),
                    replace(first, context_tokens=3.5), replace(first, peak_mib=-1), replace(first, cost_units=False)):
        assert run(sample(), estimates=(*rest, invalid)) == Match("invalid_estimates")
    assert run(sample(), estimates=(*bench.ESTIMATES, first)) == Match("invalid_estimates")
    assert run(sample(), estimates=()).error == "no_candidate"
    limits = bench.LIMITS
    for invalid in (replace(limits, margin_ms=-1), replace(limits, required_tokens=True),
                    replace(limits, policy=replace(limits.policy, hybrid=1)),
                    replace(limits, policy=replace(limits.policy, backend="not_registered"))):
        assert run(sample(), limits=invalid) == Match("invalid_limits")


def test_all_static_rejections_survive_before_profile_matching() -> None:
    count = 0
    for area in bench.AREAS:
        for f in bench.fixtures(area):
            scope = f.graph.form.scope
            for fault, graph, host in mutations(f):
                reason = validate(graph, host, scope).error
                result = match(Plan(graph, host, 1), scope, (), 102, bench.LIMITS, ())
                assert reason and result == Match(reason), fault
                count += 1
            scope.close()
            assert match(Plan(f.graph, f.host, 1), scope, (), 102, bench.LIMITS, ()) == Match("stale_turn")
            count += 1
    assert count == 950
