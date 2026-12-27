"""Static task-graph properties. No data, model, tool or executor needed."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4c3dag as bench
from scripts.xdm_r4c3c import Area, Operation
from scripts.xdm_r4c3dag import Contract, Edge, Goal, Kind, TaskGraph, TaskNode, Validation, validate
from server.session_kernel import TurnScope


def sample(op: Operation = Operation.SPAN, goal: Goal = Goal.VALUE) -> bench.Fixture:
    return next(f for f in bench.fixtures(Area.GUEST) if f.graph.form.operation is op and f.host.goal is goal)


def reject(graph: TaskGraph, host: Contract, code: str) -> None:
    verdict = validate(graph, host, host.form.scope)
    assert not verdict.valid and verdict == Validation(code)
    assert not verdict.execution_authorized and not verdict.layers and not verdict.effects


def test_canonical_parallelism_against_exhaustive_linear_orders() -> None:
    for f in bench.fixtures(Area.MUSIC):
        g, h = f.graph, f.host
        result = validate(g, h, g.form.scope)
        names = [node.name for node in g.nodes]
        orders = [order for order in permutations(names)
                  if all(order.index(e.source) < order.index(e.target) for e in g.edges)]
        assert len(orders) == (1 if h.goal is Goal.DEVICE else 6)
        assert result.valid and result.layers == f.expected
        assert sorted(name for layer in result.layers for name in layer) == sorted(names)
        for i, layer in enumerate(result.layers):
            earlier = {name for group in result.layers[:i] for name in group}
            for node in layer:
                assert {x for x in names if all(o.index(x) < o.index(node) for o in orders)} == earlier
        # Labels and declaration order must convey no hidden operation choice.
        rename = dict(zip(names, reversed(names), strict=True))
        equivalent = TaskGraph(g.form, tuple(replace(n, name=rename[n.name]) for n in g.nodes),
                               tuple(Edge(rename[e.source], rename[e.target], e.port) for e in g.edges),
                               rename[g.output])
        renamed = validate(equivalent, h, g.form.scope)
        assert renamed == replace(result, layers=tuple(tuple(sorted(rename[n] for n in row)) for row in result.layers))


def test_no_approval_or_dispatch_even_in_valid_plans() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError("unexpected dispatch")), patch.object(
        TurnScope, "claim", side_effect=AssertionError("unexpected claim")
    ):
        for op in (Operation.ON, Operation.IF_EMPTY):
            f = sample(op, Goal.DEVICE)
            result = validate(f.graph, f.host, f.host.form.scope)
            assert result.valid and result.effects == {"change"}
            assert not result.execution_authorized and result.layers[-2:] == (("confirm",), ("write",))
            with pytest.raises(ValueError, match="execution_authorized"):
                replace(result, execution_authorized=True)


def test_guard_must_precede_confirmation_and_be_shared_by_write() -> None:
    f = sample(Operation.IF_EMPTY, Goal.DEVICE)
    g, h = f.graph, f.host
    for removed in g.edges:
        reject(replace(g, edges=tuple(e for e in g.edges if e != removed)), h, "port_set")
    split = next(m for name, m, _ in bench.mutations(f) if name == "split_guard")
    reject(split, h, "guard_mismatch")
    reject(replace(g, edges=(*g.edges, Edge("write", "sensor", "late"))), h, "cycle")
    reject(replace(g, output="confirm"), h, "wrong_output")


def test_excess_host_capabilities_do_not_expand_operation() -> None:
    f = sample()
    g = f.graph
    permissive = replace(f.host, capabilities=frozenset({"home", "change", "local_model"}), max_model_calls=2)
    reject(replace(g, nodes=(*g.nodes, TaskNode("extra", Kind.WRITE))), permissive, "operation_out_of_scope")
    reject(g, replace(permissive, goal=Goal.DEVICE), "goal_mismatch")
    # No disconnected model work even if the host could afford it.
    dead = replace(g, nodes=(*g.nodes, TaskNode("shadow", Kind.LOCAL_ADVICE)),
                   edges=(*g.edges, Edge("aggregate", "shadow", "value")))
    reject(dead, permissive, "unused_node")
    reject(replace(dead, output="shadow"), permissive, "wrong_output")


def test_cannot_skip_aggregation_or_swap_sources() -> None:
    f = sample(Operation.MEAN, Goal.ADVICE)
    g, h = f.graph, f.host
    reject(replace(g, edges=(*g.edges[:-1], Edge("a", "advice", "value"))), h, "wrong_producer")
    swapped = (replace(g.edges[0], source="b"), replace(g.edges[1], source="a"), *g.edges[2:])
    reject(replace(g, edges=swapped), h, "wrong_producer")
    reject(replace(g, nodes=tuple(replace(n, kind=Kind.SPAN) if n.kind == Kind.MEAN else n for n in g.nodes)),
           h, "operation_out_of_scope")
    reject(g, replace(h, sources=(h.sources[0], h.sources[0], h.sources[2])), "source_slot")
    reject(g, replace(h, sources=h.sources[:-1]), "source_count")
    reject(g, replace(h, max_model_calls=0), "model_budget")


@pytest.mark.parametrize(("field", "value"), [("max_nodes", 0), ("max_nodes", True), ("max_nodes", 33),
                                               ("max_model_calls", -1), ("max_model_calls", True),
                                               ("max_model_calls", 9)])
def test_invalid_budget(field: str, value: int) -> None:
    f = sample()
    reject(f.graph, replace(f.host, **{field: value}), "invalid_budget")


def test_malformed_or_untrusted_descriptions_cannot_be_plans() -> None:
    f = sample()
    g, h = f.graph, f.host
    reject(g, replace(h, capabilities=frozenset({"home", "cloud"})), "invalid_capabilities")
    reject(g, replace(h, capabilities={"home"}), "invalid_capabilities")  # type: ignore[arg-type]
    reject(replace(g, nodes=()), h, "graph_size")
    reject(replace(g, edges=g.edges * 5), h, "graph_size")
    reject(replace(g, nodes=(*g.nodes, TaskNode("node\n", Kind.WRITE))), h, "node_id")
    reject(replace(g, nodes=(*g.nodes, TaskNode("extra", "send"))), h, "operation_out_of_scope")  # type: ignore[arg-type]
    reject(replace(g, output="a"), h, "wrong_output")
    reject(replace(g, edges=(*g.edges, Edge("a", "missing", "slot"))), h, "invalid_edge")
    reject(replace(g, nodes=g.nodes[1:]), h, "missing_input")


def test_form_instance_and_turn_identity_are_not_interchangeable() -> None:
    f = sample()
    g, h = f.graph, f.host
    reject(replace(g, form=replace(g.form)), h, "graph_binding")
    assert validate(g, h, TurnScope("demo", "member", 1)) == Validation("stale_turn")
    h.form.scope.member_id = "other"
    reject(g, h, "stale_turn")
    h.form.scope.close()
    reject(g, h, "stale_turn")


def test_replay_frozen_fault_matrix_and_exact_counts() -> None:
    data = bench.report()
    saved = json.loads((bench.ROOT / "benchmarks/xdm_r4c3dag/results.json").read_bytes())
    assert data == saved and data["contract_pass"] and not data["failures"] and data["grants"] == 0
    assert data["valid"] == data["order_invariant"] == 30
    assert sum(data["negative"].values()) == sum(data["reasons"].values()) == 950
    assert data["negative"]["delete"] == data["negative"]["duplicate"] == data["negative"]["dangling"] == 95
    assert data["negative"]["rewire"] == 315
    assert data["reasons"]["guard_mismatch"] == 5 and data["reasons"]["cycle"] >= 30
