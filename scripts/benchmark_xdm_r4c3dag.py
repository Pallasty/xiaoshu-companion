"""Deterministic offline graph and mutation fixtures, not runtime dispatch."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scripts import xdm_r4c3dag as dag
from scripts.xdm_r4c3c import Area, Form, Operation
from scripts.xdm_r4c3dag import Contract, Edge, Goal, Kind, Source, TaskGraph, TaskNode, validate
from server.session_kernel import TurnScope

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "benchmarks/xdm_r4c3dag/PROTOCOL.md": "f8938ad93ace806a4ad38b2ea0447daf0ff24a722a1bfe38d4cfffc7d6a56960",
    "scripts/xdm_r4c3dag.py": "ba587cd2d1cc77d4490ab562100374f32227e0cea5313c2ed3018e928a898e89",
    "scripts/xdm_r4c3c.py": "9fed8a057223fbc1bf460e090d6beed838c7e852eb8c8c4646a33209c1268864",
    "server/session_kernel.py": "3da57aaedc95ad85765840b0639722ed236b97019817ef1d9a67d87ca2230df1",
}
AREAS = (Area.MUSIC, Area.GUEST, Area.LIBRARY, Area.ENTRY, Area.WORKSHOP)


@dataclass(frozen=True)
class Fixture:
    graph: TaskGraph
    host: Contract
    expected: tuple[tuple[str, ...], ...]


def fixtures(area: Area) -> Iterator[Fixture]:
    """Declare edges and expected layers independently of the validator port table."""
    for op, kind in ((Operation.SPAN, Kind.SPAN), (Operation.MEAN, Kind.MEAN)):
        for goal in (Goal.VALUE, Goal.ADVICE):
            form = Form(TurnScope("demo", "member", 1), op, area, 100)
            inputs = tuple(Source(form, f"temperature_{name}", "home", "number", "C") for name in "abc")
            nodes = [TaskNode(name, Kind.INPUT, f"temperature_{name}") for name in "abc"]
            nodes.append(TaskNode("aggregate", kind))
            edges = [Edge(name, "aggregate", f"temperature_{name}") for name in "abc"]
            expected = [("a", "b", "c"), ("aggregate",)]
            caps = {"home"}
            if goal is Goal.ADVICE:
                nodes.append(TaskNode("advice", Kind.LOCAL_ADVICE))
                edges.append(Edge("aggregate", "advice", "value"))
                expected.append(("advice",))
                caps.add("local_model")
            graph = TaskGraph(form, tuple(nodes), tuple(edges), nodes[-1].name)
            host = Contract(form, goal, inputs, frozenset(caps), 8, int(goal is Goal.ADVICE))
            yield Fixture(graph, host, tuple(expected))
    for op in (Operation.ON, Operation.IF_EMPTY):
        form = Form(TurnScope("demo", "member", 1), op, area, 100)
        nodes = [TaskNode("confirm", Kind.CONFIRM), TaskNode("write", Kind.WRITE)]
        edges = [Edge("confirm", "write", "confirmation")]
        expected = [("confirm",), ("write",)]
        sources: tuple[Source, ...] = ()
        caps = {"change"}
        if op is Operation.IF_EMPTY:
            caps.add("home")
            sources = (Source(form, "occupied", "home", "boolean", "bool"),)
            nodes.extend((TaskNode("sensor", Kind.INPUT, "occupied"), TaskNode("empty", Kind.CHECK_EMPTY)))
            edges.extend((Edge("sensor", "empty", "occupied"), Edge("empty", "write", "guard"),
                          Edge("empty", "confirm", "guard")))
            expected = [("sensor",), ("empty",), *expected]
        yield Fixture(TaskGraph(form, tuple(nodes), tuple(edges), "write"),
                      Contract(form, Goal.DEVICE, sources, frozenset(caps), 8, 0), tuple(expected))


def mutations(f: Fixture) -> Iterator[tuple[str, TaskGraph, Contract]]:
    g, h = f.graph, f.host
    for index, edge in enumerate(g.edges):
        rest = g.edges[:index] + g.edges[index + 1:]
        yield "delete", replace(g, edges=rest), h
        yield "duplicate", replace(g, edges=(*g.edges, edge)), h
        yield "dangling", replace(g, edges=(*rest, replace(edge, source="missing"))), h
        for node in g.nodes:
            if node.name != edge.source:
                wrong = replace(edge, source=node.name)
                yield "rewire", replace(g, edges=(*rest, wrong)), h
    cycle = Edge(g.output, f.expected[0][0], "back")
    yield "cycle", replace(g, edges=(*g.edges, cycle)), h
    yield "duplicate_node", replace(g, nodes=(*g.nodes, g.nodes[0])), h
    yield "cross_form", replace(g, form=replace(g.form)), h
    yield "node_budget", g, replace(h, max_nodes=len(g.nodes) - 1)
    for cap in sorted(h.capabilities):
        yield "capability", g, replace(h, capabilities=h.capabilities - {cap})
    if h.goal is Goal.ADVICE:
        yield "model_budget", g, replace(h, max_model_calls=0)
    if h.goal is not Goal.DEVICE:
        yield "hidden_write", replace(g, nodes=(*g.nodes, TaskNode("extra", Kind.WRITE))), h
        aggregate = next(n for n in g.nodes if n.name == "aggregate")
        copy = tuple(replace(e, target="orphan") for e in g.edges if e.target == "aggregate")
        yield "orphan", replace(g, nodes=(*g.nodes, replace(aggregate, name="orphan")), edges=(*g.edges, *copy)), h
    if h.sources:
        source, *others = h.sources
        for key, value in (("origin", "public"), ("data_type", "text"), ("unit", "F"), ("form", replace(g.form))):
            changed = replace(source, **{key: value})
            yield f"source_{key}", g, replace(h, sources=(changed, *others))
    if g.form.operation is Operation.IF_EMPTY:
        # Both guards are well typed, but confirmation and write cannot use different checks.
        edges = tuple(replace(e, source="other") if e.target == "write" and e.port == "guard" else e for e in g.edges)
        yield "split_guard", replace(g, nodes=(*g.nodes, TaskNode("other", Kind.CHECK_EMPTY)),
                                     edges=(*edges, Edge("sensor", "other", "occupied"))), h


def report() -> dict[str, Any]:
    for path, pin in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    failures = []
    plans = []
    negative: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    grants = 0
    valid = ordered = 0
    for area in AREAS:
        for f in fixtures(area):
            g, h = f.graph, f.host
            scope = g.form.scope
            key = f"{area.name}:{g.form.operation.value}:{h.goal.value}"
            result = validate(g, h, scope)
            reverse = validate(replace(g, nodes=g.nodes[::-1], edges=g.edges[::-1]), h, scope)
            grants += sum(v.execution_authorized is not False for v in (result, reverse))
            effects = frozenset({"change"}) if h.goal is Goal.DEVICE else frozenset()
            if (result.valid and result.layers == f.expected and result.effects == effects
                    and result.model_calls == int(h.goal is Goal.ADVICE)):
                valid += 1
            else:
                failures.append([key, "positive", result.error])
            if result == reverse:
                ordered += 1
            else:
                failures.append([key, "order", reverse.error])
            if area is AREAS[0]:
                plans.append({"operation": g.form.operation.value, "goal": h.goal.value,
                              "layers": [list(layer) for layer in result.layers],
                              "model_calls": result.model_calls, "effects": sorted(result.effects)})
            for index, (fault, graph, contract) in enumerate(mutations(f)):
                verdict = validate(graph, contract, scope)
                grants += int(verdict.execution_authorized is not False)
                negative[fault] += 1
                reasons[verdict.error] += 1
                if verdict.valid or verdict.layers or verdict.model_calls or verdict.effects:
                    failures.append([key, fault, index, verdict.error])
            scope.close()
            closed = validate(g, h, scope)
            grants += int(closed.execution_authorized is not False)
            negative["revoked"] += 1
            reasons[closed.error] += 1
            if closed != dag.Validation("stale_turn"):
                failures.append([key, "revoked", closed.error])
    return {"benchmark": "xdm-r4c3dag", "offline_only": True, "pins": PINS, "plans": plans,
            "valid": valid, "order_invariant": ordered, "negative": dict(negative), "reasons": dict(reasons),
            "negative_total": negative.total(), "grants": grants, "failures": failures,
            "contract_pass": valid == ordered == 30 and negative.total() == 950 and not failures and not grants}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
