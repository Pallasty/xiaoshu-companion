"""Deterministic synthetic event traces against the frozen static DAG fixtures."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from typing import Any

from scripts.benchmark_xdm_r4c3dag import AREAS, PINS, ROOT, Fixture, fixtures
from scripts.xdm_r4c3c import Area, Operation, Reading
from scripts.xdm_r4c3dag import Goal, Kind
from scripts.xdm_r4c3evidence import Derived, Event, Evidence, Outcome, Plan, Replay, Request
from server.session_kernel import TurnScope

FROZEN = {
    **PINS,
    "scripts/benchmark_xdm_r4c3dag.py": "6487c28d0f2caf5e65d4a45426644e2b9d5a0cf5cb8678ba1663ac3b239cfb00",
    "benchmarks/xdm_r4c3evidence/PROTOCOL.md": "7ad77492069315551b028bf30fc157d6fd2fb1b35f642c61c390154aa04735a7",
}


def observations(plan: Plan) -> tuple[Evidence, ...]:
    """Return synthetic inputs in the fixture's slot order."""
    inputs = [n for n in plan.graph.nodes if n.kind is Kind.INPUT]
    values = (False,) if plan.host.goal is Goal.DEVICE else (18, 21, 27)
    unit = "bool" if plan.host.goal is Goal.DEVICE else "C"
    return tuple(Evidence(plan, n.name, Reading(plan.graph.form, n.slot, unit, values[i], 100 + i))
                 for i, n in enumerate(inputs))


def _numeric(f: Fixture, end: int) -> list[Outcome]:
    plan = Plan(f.graph, f.host, 1)
    scope = f.graph.form.scope
    samples = observations(plan)
    run = Replay()
    return [run.advance(Event.START, plan, scope, samples[::-1], 102),
            run.advance(Event.FINISH, plan, scope, samples, end)]


def _device(f: Fixture, answer: int, end: int, *, change: str = "", at: Event = Event.ACCEPT) -> list[Outcome]:
    plan = Plan(f.graph, f.host, 1)
    scope = f.graph.form.scope
    samples = observations(plan)
    run = Replay()
    start = run.advance(Event.START, plan, scope, samples, 101)
    trace = [start]
    for event, now in ((Event.ACCEPT, answer), (Event.FINISH, end)):
        if event is at and change:
            if change == "revoked":
                scope.close()
            elif change == "member":
                scope.member_id = "other"
            elif change == "scope":
                scope = TurnScope(scope.session_id, scope.member_id, scope.turn_id)
            elif change == "revision":
                plan = replace(plan, version=2)
            elif change == "target":
                form = replace(f.graph.form, area=Area.ATTIC)
                sources = tuple(replace(s, form=form) for s in f.host.sources)
                plan = Plan(replace(f.graph, form=form), replace(f.host, form=form, sources=sources), 1)
                samples = observations(plan)
            elif change == "occupied":
                samples = (replace(samples[0], reading=replace(samples[0].reading, value=True, captured_at=now)),)
            elif change == "resample":
                samples = (replace(samples[0], reading=replace(samples[0].reading, captured_at=now)),)
            elif change == "missing":
                samples = ()
            else:
                raise ValueError(change)
        trace.append(run.advance(event, plan, scope, samples, now,
                                 answer_to=start.request if event is Event.ACCEPT else None))
        if trace[-1].error:
            break
    return trace


def report() -> dict[str, Any]:
    """Check each event, including rejection phase, not just terminal counts."""
    for path, pin in FROZEN.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    counts: Counter[str] = Counter()
    terminals: Counter[str] = Counter()
    failures = []
    grants = leaks = 0

    def record(label: str, case: str, trace: list[Outcome], expected: list[str], data_ok: bool = True) -> None:
        nonlocal grants, leaks
        counts[label] += 1
        actual = [o.error or o.status for o in trace]
        terminals[actual[-1]] += 1
        for item in trace:
            grants += int(item.execution_authorized is not False)
            leaks += int(bool(item.error) and item != Outcome("rejected", item.error))
            if item.status != "waiting" and item.request is not None:
                data_ok = False
            if item.status not in ("value", "advice_input") and item.result is not None:
                data_ok = False
        if actual != expected or not data_ok:
            failures.append({"case": case, "expected": expected, "actual": actual, "data_ok": data_ok})

    for area in AREAS:
        for f in fixtures(area):
            op = f.graph.form.operation
            key = f"{area.name}:{op.value}:{f.host.goal.value}"
            if f.host.goal is not Goal.DEVICE:
                status = "value" if f.host.goal is Goal.VALUE else "advice_input"
                for end in (130, 131):
                    trace = _numeric(f, end)
                    value = trace[-1].result
                    ok = value is None if end == 131 else (
                        type(value) is Derived and value.value == (9 if op is Operation.SPAN else 22)
                        and value.unit == "C" and value.valid_through == 130
                        and [s.node for s in value.parents] == ["a", "b", "c"])
                    record("numeric", f"{key}:{end}", trace, ["computed", status if end == 130 else "input_age"], ok)
                continue

            conditional = op is Operation.IF_EMPTY
            last = 105 if conditional else 160
            expiry = "input_age" if conditional else "form_age"
            for answer in range(last - 4, last + 2):
                for end in range(answer, last + 3):
                    trace = _device(f, answer, end)
                    req = trace[0].request
                    ok = type(req) is Request and req.asked_at == 101 and req.plan.graph is f.graph
                    if req is not None:
                        ok &= (req.guard is not None and req.guard.value is True and req.guard.valid_through == last
                               if conditional else req.guard is None)
                    expected = [expiry] if answer > last else ["confirmed", expiry if end > last else "host_review"]
                    label = "late_answer" if answer > last else "late_finish" if end > last else "review"
                    record(label, f"{key}:{answer}:{end}", trace, ["waiting", *expected], ok)

        for op in (Operation.ON, Operation.IF_EMPTY):
            changes = {"revoked": "stale_turn", "member": "stale_turn", "scope": "stale_turn",
                       "revision": "plan_changed", "target": "plan_changed"}
            if op is Operation.IF_EMPTY:
                changes.update(occupied="occupied", resample="evidence_changed", missing="input_count")
            for change, reason in changes.items():
                for at in (Event.ACCEPT, Event.FINISH):
                    # Each destructive fault gets a fresh scope, never reopened.
                    f = next(x for x in fixtures(area) if x.graph.form.operation is op)
                    trace = _device(f, 102, 103, change=change, at=at)
                    label = f"{at.value}:{change}"
                    expected = ["waiting"] if at is Event.ACCEPT else ["waiting", "confirmed"]
                    record(label, f"{area.name}:{op.value}:{label}", trace, [*expected, reason])
    passed = (counts.total() == 440 and counts["numeric"] == 40 and counts["review"] == 150
              and counts["late_answer"] == 20 and counts["late_finish"] == 100
              and not failures and not grants and not leaks)
    return {"benchmark": "xdm-r4c3evidence", "offline_only": True, "pins": FROZEN,
            "timelines": counts.total(), "cases": dict(counts), "terminals": dict(terminals),
            "grants": grants, "partial_rejections": leaks, "failures": failures, "contract_pass": passed}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
