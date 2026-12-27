"""Independent resource matrix and multi-tick traces. Synthetic costs only."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from itertools import product
from typing import Any

from scripts.benchmark_xdm_r4c3dag import AREAS, ROOT, fixtures
from scripts.benchmark_xdm_r4c3evidence import observations
from scripts.benchmark_xdm_r4d1 import ESTIMATES, LIMITS, OFF, ON, PINS
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d1 import CATALOG
from scripts.xdm_r4d2 import Monitor, ResourceSnapshot, Slot, Update

FROZEN = {
    **PINS,
    "scripts/xdm_r4d1.py": "ac921de69fe2b5f5ae22c41498bac51f1cdbe0cc62189ed365ba42852617839a",
    "scripts/benchmark_xdm_r4d1.py": "9ae590d6c3c9e8d8e522208c7f7ec1d96751f51f9b5d03fe2f92ce74299c2b0a",
    "benchmarks/xdm_r4d2/PROTOCOL.md": "3dac5a8c13de73c8817e30a3c3c6bb49740755c6d4b8bbf13508830034abbb25",
}
COSTS = tuple(replace(e, load_ms=4200) if e.key in (OFF, ON) else e for e in ESTIMATES)
BASE = ResourceSnapshot(1, 120, 140, LIMITS, 64, 8192, 0, Slot.READY, 0)
# Slot, remaining transition supplied to matcher, independent expected load surcharge.
SLOTS = ((Slot.READY, 0, 0), (Slot.LOADING, 1300, 1300), (Slot.EMPTY, 0, 4200),
         (Slot.RELEASING, 1500, 5700), (Slot.BLOCKED, 0, None))


def timeline() -> tuple[tuple[int, ResourceSnapshot, tuple[int, ...], str, tuple[int, int, int]], ...]:
    """Expected off/on totals and (added, withdrawn, repriced) for successive observations."""
    hot = replace(BASE, captured_at=110)
    locked = replace(LIMITS, policy=replace(LIMITS.policy, backend="freehand_cli"))
    lean = replace(hot, version=7, captured_at=116, valid_through=118, limits=replace(LIMITS, cost_units=5))
    loading = replace(hot, version=10, captured_at=122, slot=Slot.LOADING, transition_ms=1300)
    refreshed = replace(hot, version=11, captured_at=123)
    return (
        (110, hot, (700, 2300), "", (2, 0, 0)),
        (111, replace(hot, version=2, captured_at=111, slot=Slot.EMPTY), (4900, 6500), "", (0, 0, 2)),
        (112, replace(hot, version=3, captured_at=112, reserved_mib=4096), (700,), "", (0, 1, 1)),
        (113, replace(hot, version=4, captured_at=113, queue_ms=4500, valid_through=118), (), "no_candidate", (0, 1, 0)),
        (114, replace(hot, version=5, captured_at=114, slot=Slot.RELEASING, transition_ms=1500),
         (6400, 8000), "", (2, 0, 0)),
        (115, replace(hot, version=6, captured_at=115, limits=locked), (), "no_candidate", (0, 2, 0)),
        (116, lean, (700,), "", (1, 0, 0)),
        (117, lean, (700,), "", (0, 0, 0)),
        (119, lean, (), "snapshot_expired", (0, 1, 0)),
        (120, replace(BASE, version=8), (700, 2300), "", (2, 0, 0)),
        (121, replace(hot, version=9, captured_at=121, slot=Slot.BLOCKED), (), "no_candidate", (0, 2, 0)),
        (122, loading, (2000, 3600), "", (2, 0, 0)),
        (123, refreshed, (700, 2300), "", (0, 0, 2)),
        (128, refreshed, (700,), "", (0, 1, 0)),
        (131, refreshed, (), "input_age", (0, 1, 0)),
    )


def report() -> dict[str, Any]:
    for path, pin in FROZEN.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    cases: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    by_slot = {slot.value: Counter() for slot, _, _ in SLOTS}
    failures = []
    external = {p.key for p in CATALOG if p.remote}
    grants = leaks = remote = 0

    def check(group: str, label: str, update: Update, expected: tuple[tuple[tuple[str, ...], int], ...],
              error: str, changes: tuple[int, int, int] | None = None) -> None:
        nonlocal grants, leaks, remote
        result = update.result
        cases[group] += 1
        outcomes[result.error or f"paths_{len(result.paths)}"] += 1
        grants += int(result.execution_authorized is not False)
        leaks += int(bool(result.error and result.paths))
        actual = tuple((tuple(key for _, key in path.bindings), path.total_ms) for path in result.paths)
        remote += sum(bool(external.intersection(keys)) for keys, _ in actual)
        delta = (update.added, update.withdrawn, update.repriced)
        if actual != expected or result.error != error or delta != (changes or (len(expected), 0, 0)):
            failures.append({"case": label, "observed": actual, "error": result.error, "delta": delta,
                             "expected": expected, "expected_error": error, "expected_delta": changes})

    for area in AREAS:
        for f in fixtures(area):
            plan = Plan(f.graph, f.host, 1)
            scope = f.graph.form.scope
            samples = observations(plan)
            op = f.graph.form.operation
            label = f"{area.name}:{op.value}"
            reducer = "span" if op is Operation.SPAN else "mean"
            if f.host.goal is Goal.DEVICE:
                check("device", label, Monitor(COSTS).observe(plan, scope, samples, 102, replace(BASE, captured_at=102)),
                      (), "host_only")
                continue
            if f.host.goal is Goal.VALUE:
                for free in (63, 64):
                    snapshot = replace(BASE, slot=Slot.BLOCKED, host_free_mib=free, reserved_mib=8192)
                    result = Monitor(COSTS).observe(plan, scope, samples, 120, snapshot)
                    check("cpu", f"{label}:{free}", result, (((reducer,), 100),) if free == 64 else (),
                          "" if free == 64 else "no_candidate")
                continue
            for state, free, queue, horizon in product(SLOTS, (4095, 4096, 8192), (0, 300, 3000), (1, 3, 5, 8, 10, 11)):
                slot, transition, extra = state
                snapshot = replace(BASE, slot=slot, transition_ms=transition, reserved_mib=8192 - free,
                                   queue_ms=queue, valid_through=120 + horizon)
                result = Monitor(COSTS).observe(plan, scope, samples, 120, snapshot)
                expected = ()
                if extra is not None:
                    expected = tuple(((reducer, key), ms + queue + extra)
                                     for key, ms, peak in ((OFF, 700, 4096), (ON, 2300, 8192))
                                     if peak <= free and ms + queue + extra <= min(10, horizon) * 1000)
                by_slot[slot.value][str(len(result.result.paths))] += 1
                check("matrix", f"{label}:{slot.value}:{free}:{queue}:{horizon}", result, expected,
                      "" if expected else "no_candidate")
            replay = Monitor(COSTS)
            for now, snapshot, totals, error, changes in timeline():
                result = replay.observe(plan, scope, samples, now, snapshot)
                expected = tuple(((reducer, key), ms) for key, ms in zip((OFF, ON), totals))
                check("timeline", f"{label}:{now}", result, expected, error, changes)
    passed = (cases == {"matrix": 2700, "timeline": 150, "device": 10, "cpu": 20}
              and not (failures or grants or leaks or remote))
    return {"benchmark": "xdm-r4d2", "synthetic_only": True, "pins": FROZEN,
            "cases": dict(cases), "total": cases.total(), "outcomes": dict(outcomes),
            "matrix_path_counts": by_slot, "remote_paths": remote, "partial_rejections": leaks,
            "grants": grants, "failures": failures, "contract_pass": passed}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
