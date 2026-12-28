"""Synthetic boundary, recovery and paired timing trials over the frozen D2D inputs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from typing import Any

from scripts import benchmark_xdm_r4d2d as prior
from scripts.benchmark_xdm_r4c3dag import AREAS, ROOT, fixtures
from scripts.benchmark_xdm_r4c3evidence import observations
from scripts.benchmark_xdm_r4d2 import BASE, COSTS
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d2 import ResourceSnapshot
from scripts.xdm_r4d2d import OFF, ON, Churn, Promotion
from scripts.xdm_r4d3 import Advisor, Decision, Phase, Quality

PINS = {
    **prior.PINS,
    "scripts/xdm_r4d2d.py": "496935fb32f284bd65dd6d070fcd07f0a3ae8a58dbba4a020c765caa99ba3cb2",
    "scripts/benchmark_xdm_r4d2d.py": "0328c1aa3287a1c95bd6adccf3e07912620ac4599ad33fdafb20d92bdda8e84c",
    "benchmarks/xdm_r4d3/PROTOCOL.md": "5e7e9fe539fc977a24d396896122403b87242eb56c4afa8e1a8c626e5a10fa89",
}
STRONG = Quality(500, 1000)
QUALITIES = (Quality(), Quality(500, None), Quality(None, 1000),
             *(Quality(500, 500 + delta) for delta in (0, 209, 210, 211, 254, 255, 500)))


def _audit(decision: Decision, allowed: frozenset[str]) -> None:
    keys = [score.key for score in decision.scores]
    if (decision.execution_authorized is not False or sorted(keys) != sorted(allowed)
            or decision.choice not in (allowed or {None}) or decision.phase is Phase.CLOSED):
        raise ValueError("invalid advice, coverage or eligibility")


def _zero_margin(frame: ResourceSnapshot) -> ResourceSnapshot:
    return replace(frame, limits=replace(frame.limits, margin_ms=0))


def boundaries() -> dict[str, Any]:
    counts: Counter[str] = Counter()
    quality_missing = ties = 0
    failures = []
    for area in AREAS:
        for f in fixtures(area):
            if f.host.goal is not Goal.ADVICE:
                continue
            plan = Plan(f.graph, f.host, 1)
            samples = observations(plan)
            for quality, horizon, queue in product(QUALITIES, (3, 8), (0, 300, 800)):
                frame = _zero_margin(replace(BASE, valid_through=120 + horizon, queue_ms=queue))
                decision = Advisor(COSTS, quality).observe(plan, f.graph.form.scope, samples, 120, frame)
                known = quality.off is not None and quality.on is not None
                quality_missing += int(not known)
                expected = {}
                for key, value, latency, cost in ((OFF, quality.off, 620, 500), (ON, quality.on, 2220, 1000)):
                    duration = latency + queue
                    if duration <= horizon * 1000:
                        pressure = max(0, duration - (horizon - 1) * 1000) * 2
                        expected[key] = (10 * value if known else 0) - duration - cost - pressure
                winner = max(expected, key=expected.get)  # off is first on an exact tie
                ties += int(expected.get(ON) == expected[OFF])
                _audit(decision, frozenset(expected))
                counts[decision.choice] += 1
                if (decision.choice != winner or decision.preferred != winner
                        or {s.key: s.utility for s in decision.scores} != expected
                        or any((s.quality_points is not None) != known for s in decision.scores)):
                    failures.append([area.name, f.graph.form.operation.value, asdict(quality), horizon, queue])
    return {"total": counts.total(), "choices": dict(counts), "missing_quality": quality_missing,
            "ties": ties, "failures": failures}


def lifecycle() -> dict[str, Any]:
    results = {}
    for name, frames in prior.stability_traces().items():
        plan = prior._plan(Operation.SPAN)
        samples = observations(plan)
        advisor = Advisor(COSTS, STRONG)
        control = prior.Trial(Operation.SPAN, 0)
        selectors = {"immediate": Promotion(1), "two_frames": Promotion(2)}
        stats = {key: Churn() for key in (*selectors, "phased")}
        last: dict[str, str | None] = dict.fromkeys(stats)
        phases: Counter[str] = Counter()
        for frame in frames:
            allowed = control.predict(frame)
            decision = advisor.observe(plan, plan.graph.form.scope, samples, frame.captured_at, _zero_margin(frame))
            _audit(decision, allowed)
            phases[decision.phase.value] += 1
            choices = {k: policy.choose(allowed) for k, policy in selectors.items()}
            choices["phased"] = decision.choice
            for k, choice in choices.items():
                stats[k].observe(last[k], choice, allowed)
                last[k] = choice
        results[name] = {"phases": dict(phases), **{k: asdict(s) for k, s in stats.items()}}
    return results


def paired(quality: Quality) -> dict[str, int]:
    stats = Churn()
    on = missed = 0
    for name, op in (("span", Operation.SPAN), ("mean", Operation.MEAN)):
        plan = prior._plan(op)
        samples = observations(plan)
        advisor = Advisor(COSTS, quality)
        control = prior.Trial(op, 0)
        last = None
        for frame, elapsed in prior._trace(name):
            allowed = control.predict(frame)
            decision = advisor.observe(plan, plan.graph.form.scope, samples, frame.captured_at, _zero_margin(frame))
            _audit(decision, allowed)
            last_choice = decision.choice
            stats.observe(last, last_choice, allowed)
            last = last_choice
            # Only after selection is the synthetic post-hoc label inspected.
            if last_choice is not None:
                on += int(last_choice == ON)
                cutoff = (min(130, frame.valid_through) - frame.captured_at) * 1000
                missed += int(elapsed[1 if last_choice == ON else 0] > cutoff)
    return {"covered": stats.covered, "on": on, "switches": stats.switches,
            "met_deadline": stats.covered - missed, "missed_deadline": missed}


def report() -> dict[str, Any]:
    for path, pin in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    matrix = boundaries()
    stability = lifecycle()
    comparison = {name: paired(q) for name, q in (("unknown", Quality()), ("gap_255", Quality(500, 755)),
                                                ("gap_500", STRONG))}
    checks = {
        "scores": matrix["total"] == 600 and not matrix["failures"],
        "coverage": all(row["immediate"]["covered"] == row["phased"]["covered"] for row in stability.values()),
        "recovery": stability["interruptions"]["phased"]["switches"] == 0,
        "paired_coverage": all(s["covered"] == 42 for s in comparison.values()),
    }
    return {"benchmark": "xdm-r4d3", "synthetic_only": True, "pins": PINS,
            "boundaries": matrix, "lifecycle": stability, "paired": comparison,
            "checks": checks, "contract_pass": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
