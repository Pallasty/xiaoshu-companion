"""D3D2B2: offline development replay, error attribution and paired routing baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

from scripts import benchmark_xdm_r4d3d2b1 as pilot
from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import plan, score
from scripts.xdm_r4d3d1 import CELLS, EFFORTS, Task
from scripts.xdm_r4d3d2a import Pair, partitions, schedule
from scripts.xdm_r4d3d2b2 import breakdown, compare, conforms

PINS = {
    "benchmarks/xdm_r4d3d2b2/PROTOCOL.md": "3dcc047ff3def0b25e212c21891ec29a155c9288af027fe27ea0558655109dfc",
    "scripts/benchmark_xdm_r4d3d2b1.py": "115aef2f07bf91e23991aff614b1846affdb9043452e0f4a5af154806e12fcc0",
}
SPLIT = "development"


def frozen_design() -> tuple[tuple[Pair, ...], frozenset[str]]:
    """Identify the pilot subset by prompt only, without ever opening the old trace."""
    for path, expected in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"development protocol drift: {path}")
    repeated = frozenset(p.task.task_id for p in pilot.frozen_pilot())
    pairs = schedule(partitions(), SPLIT)
    pinned = json.loads((ROOT / "benchmarks/xdm_r4d3d2a/results.json").read_text())["partitions"][SPLIT]
    if (any(pinned[k] != v for k, v in plan(pairs, SPLIT).items()) or len(pairs) != 64
            or len(repeated) != 8 or not repeated < {p.task.task_id for p in pairs}):
        raise ValueError("development plan drift")
    return pairs, repeated


def _arm(task: Task, arm: dict[str, Any], line: str) -> dict[str, Any]:
    # Only this function sees the private output. The policy gets a format bit, never the label.
    public = pilot._arm(arm)
    if arm["status"] != "ok":
        return {**public, "conforms": None, "diagnostic": "unavailable"}
    answer = json.loads(line)["observation"]["answer"]
    valid = conforms(task.family, answer)
    if public["correct"]:
        if not valid:
            raise ValueError("contract rejected a correct answer")
        diagnostic = "strict_correct"
    elif arm["reason"] == "invalid_json":
        diagnostic = "invalid_json"
    else:
        detail = pilot._diagnostic(task, arm, line)
        if detail in ("wrapped_match", "wrapped_mismatch", "action_only"):
            diagnostic = detail
        elif not valid:
            diagnostic = "schema_error"
        else:
            diagnostic = {"extraction": "set_mismatch", "plan": "dependency_error", "dag": "dependency_error",
                          "tool": "tool_error", "evidence": "evidence_error", "math": "numeric_error",
                          "condition": "boolean_error", "structure": "field_error"}[task.family]
    return {**public, "conforms": valid, "diagnostic": diagnostic}


def public_rows(lines: Iterable[str], build: str) -> list[dict[str, Any]]:
    """Validate the whole 128-record batch before emitting even one redacted row."""
    pairs, repeated = frozen_design()
    records = list(islice(lines, 2 * len(pairs) + 1))
    result = score(pairs, SPLIT, build, records)
    rows = []
    for pair, row in zip(pairs, result["rows"], strict=True):
        public: dict[str, Any] = {
            "family": pair.task.family, "first": pair.first, "cell": row["cell"],
            "cohort": "repeat" if pair.task.task_id in repeated else "new",
        }
        for effort in EFFORTS:
            arm = row[effort]
            public[effort] = _arm(pair.task, arm, records[arm["seq"]])
        rows.append(public)
    return rows


def _cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pairs": len(rows), "cells": breakdown(rows), **pilot.summarize(rows),
        "errors": {e: dict(Counter(r[e]["diagnostic"] for r in rows if r[e]["correct"] is False)) for e in EFFORTS},
        "gains_by_off_error": dict(Counter(r["off"]["diagnostic"] for r in rows if r["cell"] == "gain")),
        "losses_by_on_error": dict(Counter(r["on"]["diagnostic"] for r in rows if r["cell"] == "regression")),
        "by_family": {f: breakdown([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})},
        "by_first": {e: breakdown([r for r in rows if r["first"] == e]) for e in EFFORTS},
        "baselines": compare(rows),
    }


def report(rows: list[dict[str, Any]], build: str) -> dict[str, Any]:
    """Recompute aggregates from the public artifact without model access."""
    pairs, repeated = frozen_design()
    for pair, row in zip(pairs, rows, strict=True):
        cohort = "repeat" if pair.task.task_id in repeated else "new"
        if (row["cohort"], row["family"], row["first"]) != (cohort, pair.task.family, pair.first):
            raise ValueError("grouping mismatch")
        for effort in EFFORTS:
            arm = row[effort]
            if arm["correct"] is None:
                if arm["conforms"] is not None or arm["diagnostic"] != "unavailable":
                    raise ValueError("inconsistent missing label")
            elif (type(arm["correct"]) is not bool or type(arm["conforms"]) is not bool
                  or arm["correct"] != (arm["diagnostic"] == "strict_correct")
                  or (arm["correct"] and not arm["conforms"])):
                raise ValueError("inconsistent quality label")
        labels = row["off"]["correct"], row["on"]["correct"]
        if row["cell"] != CELLS.get(labels, "unavailable"):
            raise ValueError("paired outcome mismatch")
    return {"mode": "development_only", "build": build, "plan": plan(pairs, SPLIT), "pins": PINS,
            "all": _cohort(rows), **{name: _cohort([row for row in rows if row["cohort"] == name])
                                     for name in ("repeat", "new")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--pairs", action="store_true", help="emit redacted paired evidence as JSONL")
    args = parser.parse_args()
    if args.trace.resolve().is_relative_to(ROOT.resolve()):
        parser.error("keep private traces outside the project")
    try:
        with args.trace.open(encoding="utf-8") as stream:
            rows = public_rows(stream, args.build)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.pairs:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
    else:
        print(json.dumps(report(rows, args.build), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
