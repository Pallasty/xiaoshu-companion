"""Offline D3D2B2D verification. Raw completions never appear in the public evidence."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import OUTCOMES, _final, _tokens
from scripts.collect_xdm_r4d3d2b2d import manifest
from scripts.xdm_r4d3d1 import CELLS, _decode, judge
from scripts.xdm_r4d3d2b2d import ACTIONS, ARMS, CAPS, SUFFIX, Case, design, keyword_action

FIELDS = {"run", "build", "plan", "seq", "task", "arm", "reason", "answer", "latency_ms",
          "prompt_tokens", "completion_tokens"}


def _validated(cases: tuple[Case, ...], lines: Iterable[str], build: str) -> Iterator[dict[str, Any]]:
    fingerprint = manifest(cases)["plan"]
    steps = ((case.task.task_id, arm) for case in cases for arm in case.arms)
    run = None
    for i, (step, text) in enumerate(zip_longest(steps, lines)):
        if step is None or text is None:
            raise ValueError("wrong trace length")
        row = _decode(text, 131072)
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("invalid trace fields")
        if i == 0:
            run = row["run"]
            if type(run) is not str or not re.fullmatch("[0-9a-f]{32}", run):
                raise ValueError("invalid run")
        if (row["run"] != run or row["build"] != build or row["plan"] != fingerprint
                or type(row["seq"]) is not int or row["seq"] != i or (row["task"], row["arm"]) != step):
            raise ValueError("trace binding mismatch")
        if type(row["latency_ms"]) is not int or row["latency_ms"] <= 0:
            raise ValueError("invalid duration")
        _tokens(row["prompt_tokens"])
        _tokens(row["completion_tokens"])
        reason, answer = row["reason"], row["answer"]
        if (type(reason) is not str or reason not in OUTCOMES
                or (OUTCOMES[reason] != "ok" and answer is not None)
                or (reason == "invalid_json" and answer != "")
                or (reason == "final" and (type(answer) is not str or _final(answer) != (reason, answer)))):
            raise ValueError("answer/status mismatch")
        yield row


def _shape(panel: str, answer: str) -> bool:
    value = _decode(answer, 16384)
    if panel == "tool":
        return type(value) is dict and value.keys() == {"action"} and value["action"] in ACTIONS
    if panel == "structure":
        return (type(value) is dict and value.keys() == {"sent", "received"}
                and all(type(v) is int for v in value.values()))
    if panel == "condition":
        return type(value) is bool
    if panel == "math":
        return type(value) is int or (type(value) is Decimal and value == value.to_integral_value())
    raise ValueError("unexpected typed panel")


def _grade(case: Case, record: dict[str, Any]) -> dict[str, Any]:
    arm = {k: record[k] for k in ("reason", "latency_ms", "prompt_tokens", "completion_tokens")}
    answer = record["answer"]
    label = judge(case.task, answer) if answer is not None else None
    arm["correct"] = label.correct if label else None
    if case.panel not in ("budget", "extraction"):
        arm["shape"] = None if not label else record["reason"] == "final" and _shape(case.panel, answer)
    return arm


def public_rows(lines: Iterable[str], build: str) -> list[dict[str, Any]]:
    """Check the whole trace, then retain only approved measurements and labels."""
    cases = design()
    records = iter(list(_validated(cases, lines, build)))
    rows = []
    for case in cases:
        row = {"panel": case.panel, "family": case.task.family, "stratum": case.stratum,
               "arms": {arm: _grade(case, next(records)) for arm in case.arms}}
        if case.panel == "tool":
            intent = case.task.prompt.rsplit("请求：", 1)[1].removesuffix(SUFFIX)
            proposal = json.dumps({"action": keyword_action(intent)})
            row["keyword_correct"] = judge(case.task, proposal).correct
        rows.append(row)
    return rows


def _summary(rows: list[dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
    result = {}
    for key in arms:
        attempts = [row["arms"][key] for row in rows]
        tokens = [a["completion_tokens"] for a in attempts if a["completion_tokens"] is not None]
        result[key] = {
            "attempted": len(attempts), "completed": sum(a["correct"] is not None for a in attempts),
            "correct": sum(a["correct"] is True for a in attempts),
            "outcomes": dict(Counter(a["reason"] for a in attempts)),
            "latency_ms": sum(a["latency_ms"] for a in attempts),
            "token_records": len(tokens), "completion_tokens": sum(tokens) if tokens else None,
        }
        if "shape" in attempts[0]:
            result[key]["conforming"] = sum(a["shape"] is True for a in attempts)
    return result


def _paired(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    cells = Counter(dict.fromkeys(CELLS.values(), 0))
    delta = []
    for row in rows:
        left, right = row["arms"][a], row["arms"][b]
        if left["correct"] is not None and right["correct"] is not None:
            cells[CELLS[left["correct"], right["correct"]]] += 1
            delta.append(right["latency_ms"] - left["latency_ms"])
    return {"comparable": len(delta), "unavailable": len(rows) - len(delta), "cells": dict(cells),
            "delta_ms": sum(delta) if delta else None}


def report(rows: list[dict[str, Any]], build: str) -> dict[str, Any]:
    cases = design()
    for case, row in zip(cases, rows, strict=True):
        if ((case.panel, case.task.family, case.stratum) != (row["panel"], row["family"], row["stratum"])
                or set(case.arms) != row["arms"].keys()):
            raise ValueError("wrong group")
    extraction = [r for r in rows if r["panel"] == "extraction"]
    layers = {str(i): [r for r in extraction if r["stratum"] == i] for i in range(7)}
    layers["partial"] = [r for r in extraction if 1 <= r["stratum"] <= 5]
    layers["extremes"] = layers["0"] + layers["6"]
    layers["all"] = extraction
    groups = {k: {"arms": _summary(v, ("off", "on")), "on_vs_off": _paired(v, "off", "on")}
              for k, v in layers.items()}
    typed = {}
    for panel in ("math", "condition", "structure", "tool"):
        selected = [r for r in rows if r["panel"] == panel]
        typed[panel] = {"arms": _summary(selected, ARMS), "vs_off": {
            arm: _paired(selected, "off", arm) for arm in ARMS[1:]}}
        typed[panel]["vs_on"] = {arm: _paired(selected, "on", arm) for arm in ("grammar", "schema")}
        if panel == "tool":
            typed[panel]["keyword_correct"] = sum(r["keyword_correct"] for r in selected)
    budget = [r for r in rows if r["panel"] == "budget"]
    by_limit = _summary(budget, tuple(f"{e}_{cap}" for cap in CAPS for e in ("off", "on")))
    comparisons = {f"{e}_{cap}_vs_1024": _paired(budget, f"{e}_1024", f"{e}_{cap}")
                   for cap in (512, 2048) for e in ("off", "on")}
    attempts = [a for row in rows for a in row["arms"].values()]
    return {**manifest(cases), "build": build, "outcomes": dict(Counter(a["reason"] for a in attempts)),
            "extraction": groups, "constraints": typed, "budget": {"arms": by_limit, "paired": comparisons}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--rows", action="store_true")
    args = parser.parse_args()
    if args.trace.resolve().is_relative_to(ROOT.resolve()):
        parser.error("private trace must be outside the repository")
    try:
        with args.trace.open(encoding="utf-8") as stream:
            rows = public_rows(stream, args.build)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.rows:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
    else:
        print(json.dumps(report(rows, args.build), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
