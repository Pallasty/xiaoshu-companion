"""Offline pilot audit. Consume a private D3D2A trace, never send a request."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from decimal import Decimal
from itertools import islice
from pathlib import Path
from statistics import median
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.collect_xdm_r4d3d2a import plan, score
from scripts.xdm_r4d3d1 import EFFORTS, Task, _decode, judge
from scripts.xdm_r4d3d2a import Pair, partitions, schedule

PINS = {
    "scripts/collect_xdm_r4d3d2a.py": "105bdaa76d0697169ef6c4c315214830eac71b192231baa89b053d1dbb38504f",
    "scripts/xdm_r4d3d2a.py": "7d15eac51b605dd09da6c278cdbf69d2745277022cdf88ce49d29aee3d574d04",
    "benchmarks/xdm_r4d3d2a/results.json": "c0bcc6260b991d70e27f6fd667cee819ae62f0227956e225746803e89c85ae69",
}


def frozen_pilot() -> tuple[Pair, ...]:
    """Require the exact original development subset, profile and request order."""
    for path, expected in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"pilot dependency drift: {path}")
    pinned = json.loads((ROOT / "benchmarks/xdm_r4d3d2a/results.json").read_text())["pilot_subset"]
    pairs = schedule(partitions(), "pilot")
    if (plan(pairs, "pilot") != pinned or len({p.task.family for p in pairs}) != 8
            or Counter(p.first for p in pairs) != {"on": 4, "off": 4}):
        raise ValueError("pilot plan drift")
    return pairs


def _stats(values: list[int]) -> dict[str, Any]:
    return {"n": len(values), "sum": sum(values) if values else None,
            "median": median(values) if values else None}


def _arm(arm: dict[str, Any]) -> dict[str, Any]:
    """Whitelist public evidence, including neither final text nor raw labels."""
    return {"correct": arm["label"]["correct"] if arm["label"] is not None else None,
            **{k: arm[k] for k in ("reason", "latency_ms", "prompt_tokens", "completion_tokens")}}


def _diagnostic(task: Task, arm: dict[str, Any], line: str) -> str:
    """Post-hoc error typing only. Never repair an answer or change a quality label."""
    if arm["reason"] != "final" or arm["label"]["correct"]:
        return ""
    raw = json.loads(line)["observation"]["answer"]
    value = _decode(raw, 16_384)
    if type(value) is dict:
        if type(task.target) in (int, bool) and len(value) == 1:
            scalar = next(iter(value.values()))
            if type(scalar) is bool:
                text = json.dumps(scalar)
            elif type(scalar) in (int, Decimal):
                text = str(scalar)
            else:
                return "wrong_type"
            return "wrapped_match" if judge(task, text).correct else "wrapped_mismatch"
        if task.family == "tool" and value.keys() == task.target.keys():
            if {k for k in value if value[k] != task.target[k]} == {"action"}:
                return "action_only"
    return arm["label"]["reason"]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep all attempts separate from same-task, dual-completion comparisons."""
    paired = [r for r in rows if r["cell"] != "unavailable"]
    attempts = {}
    flags = set()
    for effort in EFFORTS:
        arms = [r[effort] for r in rows]
        outcomes = Counter(a["reason"] for a in arms)
        flags.update(outcomes.keys() - {"final"})
        attempts[effort] = {
            "outcomes": dict(outcomes), "attempted": len(arms),
            "completed": sum(a["correct"] is not None for a in arms),
            "correct": sum(a["correct"] is True for a in arms),
            "latency_ms": _stats([a["latency_ms"] for a in arms]),
        }
        for metric in ("prompt_tokens", "completion_tokens"):
            values = [a[metric] for a in arms if a[metric] is not None]
            if len(values) != len(arms):
                flags.add("missing_" + metric)
            attempts[effort][metric] = _stats(values)

    comparison = {"n": len(paired), "unavailable": len(rows) - len(paired),
                  "correct": {e: sum(r[e]["correct"] for r in paired) for e in EFFORTS}}
    for metric in ("latency_ms", "completion_tokens"):
        delta = [r["on"][metric] - r["off"][metric] for r in paired
                 if all(r[e][metric] is not None for e in EFFORTS)]
        comparison["delta_" + metric] = {**_stats(delta), "positive": sum(d > 0 for d in delta)}
    comparison["extra_ms_by_cell"] = {
        cell: sum(r["on"]["latency_ms"] - r["off"]["latency_ms"] for r in paired if r["cell"] == cell)
        for cell in sorted({r["cell"] for r in paired})
    }
    return {"all_attempts": attempts, "paired": comparison, "review_flags": sorted(flags)}


def report(lines: Iterable[str], build: str) -> dict[str, Any]:
    """Strictly replay all 16 records before constructing any public output."""
    pairs = frozen_pilot()
    records = list(islice(lines, 2 * len(pairs) + 1))
    result = score(pairs, "pilot", build, records)
    rows = [{"family": r["family"], "first": p.first, "cell": r["cell"],
             **{e: _arm(r[e]) for e in EFFORTS}}
            for p, r in zip(pairs, result["rows"], strict=True)]
    for pair, row, source in zip(pairs, rows, result["rows"], strict=True):
        for effort in EFFORTS:
            arm = source[effort]
            diagnostic = _diagnostic(pair.task, arm, records[arm["seq"]])
            if diagnostic:
                row[effort]["diagnostic"] = diagnostic
    return {"mode": "pilot_only", "plan": plan(pairs, "pilot"), "build": build,
            "cells": result["cells"], "rows": rows, **summarize(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--build", required=True)
    args = parser.parse_args()
    if args.trace.resolve().is_relative_to(ROOT.resolve()):
        parser.error("keep traces outside the project")
    try:
        with args.trace.open(encoding="utf-8") as stream:
            output = report(stream, args.build)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
