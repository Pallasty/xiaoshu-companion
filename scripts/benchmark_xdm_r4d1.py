"""Frozen synthetic deadline and policy matrix. No model estimates are measurements."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from scripts.benchmark_xdm_r4c3dag import AREAS, ROOT, fixtures
from scripts.benchmark_xdm_r4c3evidence import FROZEN, observations
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d1 import CATALOG, Estimate, Limits, Match, match
from server.xacr import Policy

PINS = {
    **FROZEN,
    "server/xacr.py": "cb0defc1f9eb1d6fafb56ba6530141cb37c04f88b6f55a975b21fe2d6a88ef81",
    "scripts/xdm_r4c3evidence.py": "03527058d4452bb15835e387c22aa6ef337ae6bd83b9c3d1261bc5e0b81e7cb1",
    "scripts/benchmark_xdm_r4c3evidence.py": "8b6f40d030641e981c305010634cc3345e875120078c209da08637a81d3906b8",
    "benchmarks/xdm_r4d1/PROTOCOL.md": "bf7ddbdba3e437ca858ddb58f22358e117ef6224d7fcb27eafd91c0970fa6b27",
}
OFF, ON = "local_qwen4:off", "local_qwen4:on"
BOTH = (OFF, ON)
LIMITS = Limits(Policy("auto", hybrid=True, guest=False, budget_available=True, desktop_allowed=True,
                       fast_enabled=True), memory_mib=8192, cost_units=10, required_tokens=2048, margin_ms=80)
ESTIMATES = (
    Estimate("span", 0, 0, 15, 5, 64, 1, 0),
    Estimate("mean", 0, 0, 15, 5, 64, 1, 0),
    Estimate(OFF, 100, 200, 500, 100, 4096, 4, 4096),
    Estimate(ON, 200, 500, 2000, 200, 8192, 9, 8192),
    # Artificially attractive costs must not override interface or privacy restrictions.
    *(Estimate(key, 0, 0, 1, 0, 1, 0, 100000) for key in (
        "ridge", "qwen4_shallow", "fast_2b:off", "muse_glimmer_1_5_30b_iq3_xxs",
        "freehand_cli:high", "codex_exec:low")),
)


def scenarios() -> Iterator[tuple[str, Limits, tuple[Estimate, ...], tuple[str, ...]]]:
    """Independent expected effort sets at t=127 (3000ms left)."""
    for label, limits, expected in (
        ("memory_exact", replace(LIMITS, memory_mib=4096), (OFF,)),
        ("memory_short", replace(LIMITS, memory_mib=4095), ()),
        ("cost_exact", replace(LIMITS, cost_units=5), (OFF,)),
        ("cost_short", replace(LIMITS, cost_units=4), ()),
        ("context_exact", replace(LIMITS, required_tokens=8192), (ON,)),
        ("context_short", replace(LIMITS, required_tokens=8193), ()),
        ("margin_plus_one", replace(LIMITS, margin_ms=81), (OFF,)),
    ):
        yield label, limits, ESTIMATES, expected
    p = LIMITS.policy
    for label, policy, expected in (
        ("private", replace(p, private=True), BOTH),
        ("local_lock", replace(p, backend="local_qwen4"), BOTH),
        ("remote_lock", replace(p, backend="freehand_cli"), ()),
        ("offline", replace(p, hybrid=False), ()),
        ("unavailable", replace(p, unavailable=frozenset({"local_qwen4"})), ()),
    ):
        yield label, replace(LIMITS, policy=policy), ESTIMATES, expected
    yield "missing_on", LIMITS, tuple(e for e in ESTIMATES if e.key != ON), (OFF,)
    yield "missing_reducer", LIMITS, ESTIMATES[2:], ()
    for field in ("queue_ms", "load_ms", "compute_ms", "verify_ms"):
        changed = tuple(replace(e, **{field: getattr(e, field) + 1}) if e.key == ON else e for e in ESTIMATES)
        yield f"{field}_plus_one", LIMITS, changed, (OFF,)


def report() -> dict[str, Any]:
    for path, pin in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    totals: Counter[str] = Counter()
    cases: Counter[str] = Counter()
    failures = []
    grants = leaks = remote = 0
    external = {p.key for p in CATALOG if p.remote}

    def record(case: str, key: str, result: Match, expected: tuple[tuple[str, ...], ...], error: str) -> None:
        nonlocal grants, leaks, remote
        actual = tuple(tuple(profile for _, profile in path.bindings) for path in result.paths)
        grants += int(result.execution_authorized is not False)
        leaks += int(bool(result.error and result.paths))
        remote += sum(bool(external.intersection(path)) for path in actual)
        cases[case] += 1
        totals[result.error or f"paths_{len(actual)}"] += 1
        if actual != expected or result.error != error:
            failures.append([key, case, error, [list(x) for x in expected], result.error, [list(x) for x in actual]])

    for area in AREAS:
        for f in fixtures(area):
            plan = Plan(f.graph, f.host, 1)
            scope = f.graph.form.scope
            samples = observations(plan)
            key = f"{area.name}:{f.graph.form.operation.value}:{f.host.goal.value}"
            if f.host.goal is Goal.DEVICE:
                record("device", key, match(plan, scope, samples, 102, LIMITS, ESTIMATES), (), "host_only")
                continue
            reducer = "span" if f.graph.form.operation is Operation.SPAN else "mean"
            for now in range(102, 132):
                expected = ()
                if now < 130:
                    if f.host.goal is Goal.VALUE:
                        expected = ((reducer,),)
                    else:
                        expected = tuple((reducer, effort) for effort in (BOTH if now <= 127 else (OFF,)))
                error = {130: "no_candidate", 131: "input_age"}.get(now, "")
                result = match(plan, scope, samples, now, LIMITS, ESTIMATES)
                record("time_sweep", f"{key}:{now}", result, expected, error)
            if f.host.goal is Goal.ADVICE:
                for case, limits, estimates, efforts in scenarios():
                    expected = tuple((reducer, effort) for effort in efforts)
                    result = match(plan, scope, samples, 127, limits, estimates)
                    record(case, key, result, expected, "" if expected else "no_candidate")
    passed = (cases.total() == 790 and cases["time_sweep"] == 600 and cases["device"] == 10
              and not (failures or grants or leaks or remote))
    return {"benchmark": "xdm-r4d1", "synthetic_only": True, "pins": PINS,
            "profiles": [p.key for p in CATALOG], "cases": dict(cases), "total": cases.total(),
            "outcomes": dict(totals), "remote_paths": remote, "partial_rejections": leaks, "grants": grants,
            "failures": failures, "contract_pass": passed}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
