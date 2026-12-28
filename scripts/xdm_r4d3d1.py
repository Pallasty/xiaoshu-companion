"""Blind, deterministic answer checks and complete paired replay. No dispatch."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from decimal import Decimal, InvalidOperation
from typing import Any

from scripts.xdm_r4c3dag import Contract, Edge, Kind, TaskGraph, TaskNode, validate

EFFORTS = ("off", "on")
CELLS = {(True, True): "both_correct", (False, True): "gain",
         (True, False): "regression", (False, False): "both_wrong"}


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("non-finite number")


def _decode(text: str, limit: int) -> Any:
    if type(text) is not str or len(text) > limit:
        raise ValueError("invalid text")
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_constant,
                          parse_float=Decimal)
    except (RecursionError, InvalidOperation) as exc:
        raise ValueError("invalid JSON") from exc


@dataclass(frozen=True, slots=True)
class Order:
    steps: tuple[str, ...]
    before: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Task:
    """Host-owned rubric. Only prompt is model input."""

    family: str
    prompt: str
    target: int | bool | dict[str, Any] | frozenset[str] | Order | Contract

    @property
    def task_id(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Verdict:
    correct: bool
    reason: str
    # Only valid extraction lists have meaningful item counts.
    items: dict[str, int] | None = None


def _strings(value: Any, size: int | None = None) -> bool:
    return (type(value) is list and (size is None or len(value) == size)
            and all(type(v) is str for v in value))


def _graph_error(host: Contract, value: Any) -> str:
    if type(value) is not dict or value.keys() != {"nodes", "edges", "output"}:
        return "graph_schema"
    for key in ("nodes", "edges"):
        if type(value[key]) is not list or not all(_strings(row, 3) for row in value[key]):
            return "graph_schema"
    try:
        nodes = tuple(TaskNode(name, Kind(kind), slot) for name, kind, slot in value["nodes"])
    except ValueError:
        return "graph_kind"
    edges = tuple(Edge(*row) for row in value["edges"])
    graph = TaskGraph(host.form, nodes, edges, value["output"])
    result = validate(graph, host, host.form.scope)
    if result.execution_authorized is not False:
        raise RuntimeError("static validation unexpectedly granted authority")
    return result.error


def _exact(value: Any, target: Any) -> bool:
    # The exact rubrics use only objects, strings, booleans and integers.
    if type(value) is not type(target):
        return False
    if type(target) is dict:
        return value.keys() == target.keys() and all(_exact(value[k], v) for k, v in target.items())
    return value == target


def judge(task: Task, answer: str) -> Verdict:
    """Grade one completion without seeing backend, effort, timing or its peer."""
    try:
        value = _decode(answer, 16_384)
    except ValueError:
        return Verdict(False, "invalid_json")
    target = task.target
    if isinstance(target, Contract):
        error = _graph_error(target, value)
        return Verdict(not error, error or "ok")
    if isinstance(target, (Order, frozenset)):
        if not _strings(value) or len(value) != len(set(value)):
            return Verdict(False, "not_unique_strings")
        if isinstance(target, frozenset):
            found = set(value)
            return Verdict(found == target, "ok" if found == target else "set_mismatch",
                           {"tp": len(target & found), "fp": len(found - target), "fn": len(target - found)})
        positions = {step: i for i, step in enumerate(value)}
        ok = positions.keys() == set(target.steps) and all(
            positions[a] < positions[b] for a, b in target.before
        )
    elif type(target) is int:
        tolerance = Decimal("0.01")
        ok = type(value) in (int, Decimal) and target - tolerance <= value <= target + tolerance
    else:
        ok = _exact(value, target)
    return Verdict(ok, "ok" if ok else "mismatch")


@dataclass(frozen=True, slots=True)
class Observation:
    task_id: str
    backend: str
    effort: str
    status: str
    latency_ms: int
    answer: str | None

    @classmethod
    def parse(cls, line: str) -> Observation:
        """Invalid run metadata invalidates the batch, not the answer quality."""
        row = _decode(line, 131_072)
        if type(row) is not dict or row.keys() != {f.name for f in fields(cls)}:
            raise ValueError("invalid observation fields")
        sample = cls(**row)
        if (type(sample.task_id) is not str or type(sample.backend) is not str
                or not sample.backend.strip() or sample.effort not in EFFORTS
                or sample.status not in ("ok", "timeout", "error")
                or type(sample.latency_ms) is not int or sample.latency_ms <= 0):
            raise ValueError("invalid observation metadata")
        if sample.status == "ok":
            if type(sample.answer) is not str:
                raise ValueError("missing completion")
        elif sample.answer is not None:
            raise ValueError("unexpected completion")
        return sample


def replay(tasks: tuple[Task, ...], backend: str, lines: Iterable[str]) -> dict[str, Any]:
    """Validate an entire preselected partition before scoring; never drop missing arms."""
    ids = {t.task_id for t in tasks}
    if not ids or len(ids) != len(tasks):
        raise ValueError("empty or duplicate tasks")
    observations: dict[tuple[str, str], Observation] = {}
    for line in lines:
        obs = Observation.parse(line)
        key = obs.task_id, obs.effort
        if obs.backend != backend or obs.task_id not in ids or key in observations:
            raise ValueError("unexpected backend, task or repeated effort")
        observations[key] = obs
    if len(observations) != 2 * len(tasks):
        raise ValueError("incomplete partition")

    cells = Counter(dict.fromkeys(CELLS.values(), 0))
    rows = []
    for task in tasks:
        arms = [observations[task.task_id, effort] for effort in EFFORTS]
        labels = [judge(task, arm.answer) if arm.answer is not None else None for arm in arms]
        off, on = labels
        cell, dq, dt = "unavailable", None, None
        if off is not None and on is not None:
            cell = CELLS[off.correct, on.correct]
            dq = int(on.correct) - int(off.correct)
            dt = arms[1].latency_ms - arms[0].latency_ms
            cells[cell] += 1
        rows.append({"task_id": task.task_id, "family": task.family, "cell": cell,
                     "delta_quality": dq, "delta_latency_ms": dt,
                     **{arm.effort: {"status": arm.status, "latency_ms": arm.latency_ms,
                                    "label": asdict(label) if label else None}
                        for arm, label in zip(arms, labels, strict=True)}})
    return {"backend": backend, "pairs": len(tasks), "comparable": cells.total(),
            "unavailable": len(tasks) - cells.total(), "cells": dict(cells), "rows": rows}
