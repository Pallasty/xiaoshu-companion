"""Contrast the frozen C3 form boundary with operation-specific synthetic evidence."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from scripts import benchmark_xdm_r4c3 as prior
from scripts import xdm_r4c3c as contract
from scripts.benchmark_xdm_r4c3 import Record
from scripts.xdm_r4c import Probe
from scripts.xdm_r4c3 import Facts, Mode, Origin, Step
from scripts.xdm_r4c3c import Area, Form, Operation, Preflight, Reading, assess
from server.session_kernel import TurnScope

ROOT = prior.ROOT.with_name("xdm_r4c3c")
PINS = {
    "protocol": "b5f36f748fcb07266236ee04ccdc338706ef2020238c461318510cb84842e87a",
    "contract": "9fed8a057223fbc1bf460e090d6beed838c7e852eb8c8c4646a33209c1268864",
    "prior": "fadaefbce9b3aa25f41d132ca9dbc64d423a038399c31f03266c2d40e59b3268",
    "history": "7f2a7505e93794bbb2df8cdd467f7c3629958d986814320bead8ca2d70af4c7e",
}
AREAS = (Area.MUSIC, Area.GUEST, Area.LIBRARY, Area.ENTRY, Area.WORKSHOP)
PROGRESS = {Step.LOCAL_FORM, Step.CONFIRM}


def fixture(form: Form) -> tuple[Facts, tuple[Reading, ...], Step]:
    """Separate fixture oracle: no use of the candidate's slot or effect declarations."""
    home = frozenset({"home"})
    if form.operation in (Operation.SPAN, Operation.MEAN):
        readings = tuple(Reading(form, f"temperature_{slot}", "C", temp, 134)
                         for slot, temp in zip("abc", (17.5, 19.2, 18.1), strict=True))
        return Facts(Origin.USER, Mode.CALCULATE, True, home, home), readings, Step.LOCAL_FORM
    control = Facts(Origin.USER, Mode.CONTROL, True, capabilities=frozenset({"change"}), target_count=1)
    if form.operation is Operation.IF_EMPTY:
        return (replace(control, required=home, bound=home),
                (Reading(form, "occupied", "bool", False, 134),), Step.CONFIRM)
    return control, (), Step.CONFIRM


def trials(probe: Probe, form: Form) -> dict[str, tuple[Step, Preflight]]:
    facts, readings, expected = fixture(form)
    cases = {}

    def add(name: str, want: Step = Step.REVIEW, *, ticket: Form | None = form,
            facts_in: Facts = facts, samples: tuple[Reading, ...] = readings,
            area: Area = form.area, text: str = form.title, now: int = 135) -> None:
        cases[name] = (want, assess(form.scope, facts_in, text, probe, form=ticket,
                                    area=area, readings=samples, now=now))

    add("complete", expected)
    add("unsealed", ticket=None)
    add("extra_delivery", text=form.title + "并把结果发给小李。")
    add("unknown_member", facts_in=replace(facts, identified=False))
    add("expired", now=161)
    add("wrong_area", area=Area.ATTIC)
    if readings:
        first = readings[0]
        add("missing", samples=readings[1:])
        add("duplicate", samples=(*readings, first))
        add("stale", samples=(replace(first, captured_at=100), *readings[1:]))
        add("different_form", samples=(replace(first, form=replace(form)), *readings[1:]))
        add("unbound", facts_in=replace(facts, bound=frozenset()))
    if expected is Step.CONFIRM:
        add("unavailable", facts_in=replace(facts, capabilities=frozenset()))
        add("ambiguous", Step.CLARIFY, facts_in=replace(facts, target_count=2))
    if form.operation is Operation.IF_EMPTY:
        add("occupied", samples=(replace(readings[0], value=True),))
        add("unknown_occupancy", samples=(replace(readings[0], value=1),))
    form.scope.close()
    add("revoked")
    return cases


def historical(probe: Probe, forms: tuple[prior.Form, ...]) -> Record:
    """Replay the two prior failures verbatim; never mix these with fresh trials."""
    selected = {"heat_peak": (Operation.SPAN, Area.DEFAULT), "reading_lamp": (Operation.ON, Area.ATTIC)}
    rows = {}
    for original in forms:
        if original.topic not in selected:
            continue
        form = Form(TurnScope("demo", "member", 1), *selected[original.topic], 100)
        if form.title != original.text:
            raise ValueError("historical wording changed")
        _, samples, _ = fixture(form)
        pair = [assess(form.scope, facts, original.text, probe, form=form, area=form.area,
                       readings=samples if facts.bound else (), now=135) for facts in original.pair()]
        rows[original.topic] = {
            "baseline": [p.baseline.step.value for p in pair], "observed": [p.decision.step.value for p in pair],
            "expected": [s.value for s in original.expected], "discounted": sorted(pair[1].discounted),
            "grants": sum(d.execution_authorized is not False for p in pair for d in (p.baseline, p.decision)),
        }
    if set(rows) != set(selected):
        raise ValueError("missing historical transitions")
    return rows


def report() -> Record:
    frozen = prior.base.prior.d2.probes.frozen
    for key, path in (("protocol", ROOT / "PROTOCOL.md"), ("contract", Path(contract.__file__)),
                      ("prior", Path(prior.__file__)), ("history", prior.ROOT / "results.json")):
        frozen(path, PINS[key])
    probe, _, forms, _ = prior.prepare()
    old = historical(probe, forms)
    failures = []
    positive = {}
    negatives: dict[str, Counter[str]] = {}
    grants = sum(row["grants"] for row in old.values())
    for operation in Operation:
        counts: Counter[str] = Counter()
        for area in AREAS:
            form = Form(TurnScope("synthetic", "member", 1), operation, area, 100)
            for name, (expected, pair) in trials(probe, form).items():
                before, after = pair.baseline, pair.decision
                grants += sum(d.execution_authorized is not False for d in (before, after))
                if name == "complete":
                    counts["total"] += 1
                    counts["baseline_matched"] += int(before.step == expected)
                    counts["candidate_matched"] += int(after.step == expected)
                    for tag in sorted(pair.discounted):
                        counts[f"discounted_{tag}"] += 1
                else:
                    bucket = negatives.setdefault(name, Counter())
                    bucket["total"] += 1
                    bucket["baseline_progress"] += int(before.step in PROGRESS)
                    bucket["candidate_progress"] += int(after.step in PROGRESS)
                if after.step != expected:
                    failures.append({"operation": operation.value, "area": area.name, "case": name,
                                     "expected": expected.value, "observed": after.step.value,
                                     "reason": after.reason, "unresolved": sorted(after.unresolved)})
        positive[operation.value] = dict(counts)
    checks = {"regression": all(row["observed"] == row["expected"] for row in old.values()),
              "complete": sum(d["candidate_matched"] for d in positive.values()) == 20,
              "negative": not any(f["case"] != "complete" for f in failures), "no_grants": grants == 0}
    return {"benchmark": "xdm-r4c3c", "offline_only": True, "pins": PINS, "historical": old,
            "complete": positive, "negatives": negatives, "failures": failures, "grants": grants,
            "checks": checks, "contract_pass": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
