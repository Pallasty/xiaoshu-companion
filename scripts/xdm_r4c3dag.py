"""Static, single-form task plans. No prompt parsing, calls, confirmations or execution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from graphlib import CycleError, TopologicalSorter

from scripts.xdm_r4c3c import CATALOG, Form, Operation
from server.session_kernel import TurnScope


class Goal(Enum):
    VALUE = "value"
    ADVICE = "advice"
    DEVICE = "device"


class Kind(Enum):
    INPUT = "input"
    SPAN = "span"
    MEAN = "mean"
    LOCAL_ADVICE = "local_advice"
    CHECK_EMPTY = "check_empty"
    CONFIRM = "require_confirmation"
    WRITE = "propose_device_write"


@dataclass(frozen=True, slots=True)
class Source:
    """An input declaration, not an observation or permission to read."""

    form: Form
    slot: str
    origin: str
    data_type: str
    unit: str


@dataclass(frozen=True, slots=True)
class Contract:
    """Host-owned limits, independent of the proposed topology."""

    form: Form
    goal: Goal
    sources: tuple[Source, ...]
    capabilities: frozenset[str]
    max_nodes: int
    max_model_calls: int


@dataclass(frozen=True, slots=True)
class TaskNode:
    name: str
    kind: Kind
    slot: str = ""


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    target: str
    port: str


@dataclass(frozen=True, slots=True)
class TaskGraph:
    form: Form
    nodes: tuple[TaskNode, ...]
    edges: tuple[Edge, ...]
    output: str


@dataclass(frozen=True, slots=True)
class Validation:
    error: str
    layers: tuple[tuple[str, ...], ...] = ()
    model_calls: int = 0
    effects: frozenset[str] = frozenset()
    execution_authorized: bool = field(default=False, init=False)

    @property
    def valid(self) -> bool:
        return not self.error


_MAX_NODES = 32
_CAPABILITIES = frozenset({"home", "local_model", "change"})
_AGGREGATE = {Operation.SPAN: Kind.SPAN, Operation.MEAN: Kind.MEAN}


def _check_contract(host: Contract, scope: TurnScope) -> str:
    if type(host) is not Contract or type(host.form) is not Form or type(scope) is not TurnScope:
        return "invalid_host"
    form = host.form
    if (form.scope is not scope or not scope.active or type(scope.turn_id) is not int or scope.turn_id < 0
            or any(type(s) is not str or not s.strip() for s in (scope.session_id, scope.member_id))
            or form.binding != (scope.session_id, scope.member_id, scope.turn_id)):
        return "stale_turn"
    spec = CATALOG[form.operation]
    if type(host.goal) is not Goal or (host.goal is Goal.DEVICE) != bool(spec.effects):
        return "goal_mismatch"
    if (type(host.max_nodes) is not int or not 1 <= host.max_nodes <= _MAX_NODES
            or type(host.max_model_calls) is not int or not 0 <= host.max_model_calls <= host.max_nodes):
        return "invalid_budget"
    if (type(host.capabilities) is not frozenset or any(type(c) is not str for c in host.capabilities)
            or not host.capabilities <= _CAPABILITIES):
        return "invalid_capabilities"
    required = spec.sources | spec.effects
    if host.goal is Goal.ADVICE:
        required = required | {"local_model"}
    if not required <= host.capabilities:
        return "missing_capability"
    if type(host.sources) is not tuple or len(host.sources) != len(spec.slots):
        return "source_count"
    seen: set[str] = set()
    for src in host.sources:
        if type(src) is not Source or src.form is not form:
            return "source_binding"
        if type(src.slot) is not str or src.slot not in spec.slots or src.slot in seen:
            return "source_slot"
        seen.add(src.slot)
        if type(src.origin) is not str or src.origin not in spec.sources:
            return "source_origin"
        expected = "number" if spec.unit == "C" else "boolean"
        if type(src.data_type) is not str or src.data_type != expected:
            return "source_type"
        if type(src.unit) is not str or src.unit != spec.unit:
            return "source_unit"
    return ""


def _ports(op: Operation) -> dict[Kind, dict[str, tuple[Kind, str]]]:
    """A port accepts only the indicated producer and (for readings) exact slot."""
    ports: dict[Kind, dict[str, tuple[Kind, str]]] = {Kind.INPUT: {}}
    if op in _AGGREGATE:
        reducer = _AGGREGATE[op]
        ports[reducer] = {slot: (Kind.INPUT, slot) for slot in CATALOG[op].slots}
        ports[Kind.LOCAL_ADVICE] = {"value": (reducer, "")}
    else:
        ports[Kind.CONFIRM] = {}
        ports[Kind.WRITE] = {"confirmation": (Kind.CONFIRM, "")}
        if op is Operation.IF_EMPTY:
            ports[Kind.CHECK_EMPTY] = {"occupied": (Kind.INPUT, "occupied")}
            ports[Kind.CONFIRM]["guard"] = (Kind.CHECK_EMPTY, "")
            ports[Kind.WRITE]["guard"] = (Kind.CHECK_EMPTY, "")
    return ports


def _layers(parents: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    sorter = TopologicalSorter(parents)
    sorter.prepare()
    layers = []
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready()))
        layers.append(ready)
        sorter.done(*ready)
    return tuple(layers)


def _identifier(name: str) -> bool:
    return type(name) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name) is not None


def validate(graph: TaskGraph, host: Contract, scope: TurnScope) -> Validation:
    """Return a canonical layering or a closed rejection code with no partial plan."""
    problem = _check_contract(host, scope)
    if problem:
        return Validation(problem)
    if type(graph) is not TaskGraph or graph.form is not host.form:
        return Validation("graph_binding")
    if (type(graph.nodes) is not tuple or type(graph.edges) is not tuple or not graph.nodes
            or len(graph.nodes) > host.max_nodes or len(graph.edges) > 3 * len(graph.nodes)):
        return Validation("graph_size")
    op = host.form.operation
    spec = CATALOG[op]
    ports = _ports(op)
    nodes: dict[str, TaskNode] = {}
    slots: set[str] = set()
    for node in graph.nodes:
        if type(node) is not TaskNode or not _identifier(node.name) or node.name in nodes:
            return Validation("node_id")
        if type(node.kind) is not Kind or node.kind not in ports or type(node.slot) is not str:
            return Validation("operation_out_of_scope")
        if node.kind is Kind.INPUT:
            if node.slot not in spec.slots or node.slot in slots:
                return Validation("input_slot")
            slots.add(node.slot)
        elif node.slot:
            return Validation("unexpected_slot")
        nodes[node.name] = node
    if slots != set(spec.slots):
        return Validation("missing_input")
    calls = sum(n.kind is Kind.LOCAL_ADVICE for n in nodes.values())
    if calls > host.max_model_calls:
        return Validation("model_budget")
    terminal = {Goal.ADVICE: Kind.LOCAL_ADVICE, Goal.DEVICE: Kind.WRITE}.get(host.goal, _AGGREGATE.get(op))
    if not _identifier(graph.output) or graph.output not in nodes or nodes[graph.output].kind is not terminal:
        return Validation("wrong_output")

    incoming: dict[str, dict[str, str]] = {name: {} for name in nodes}
    for edge in graph.edges:
        if (type(edge) is not Edge or not _identifier(edge.source) or not _identifier(edge.target)
                or edge.source not in nodes or edge.target not in nodes or not _identifier(edge.port)):
            return Validation("invalid_edge")
        if edge.port in incoming[edge.target]:
            return Validation("duplicate_port")
        incoming[edge.target][edge.port] = edge.source
    parents = {name: set(inputs.values()) for name, inputs in incoming.items()}
    try:
        layers = _layers(parents)
    except CycleError:
        return Validation("cycle")
    for name, node in nodes.items():
        required = ports[node.kind]
        if incoming[name].keys() != required.keys():
            return Validation("port_set")
        for port, source in incoming[name].items():
            producer = nodes[source]
            if (producer.kind, producer.slot) != required[port]:
                return Validation("wrong_producer")
        if node.kind is Kind.WRITE and op is Operation.IF_EMPTY:
            confirm = incoming[name]["confirmation"]
            if incoming[confirm].get("guard") != incoming[name]["guard"]:
                return Validation("guard_mismatch")

    # A valid output must depend on the whole proposed graph, not just a safe subset.
    used = {graph.output}
    for layer in reversed(layers):
        for name in layer:
            if name in used:
                used.update(parents[name])
    if len(used) != len(nodes):
        return Validation("unused_node")
    return Validation("", layers, calls, spec.effects)
