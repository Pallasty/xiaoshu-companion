"""Paired synthetic counterfactuals for forecast errors, margins and promotion churn."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from typing import Any

from scripts.benchmark_xdm_r4c3dag import AREAS, ROOT, fixtures
from scripts.benchmark_xdm_r4c3evidence import observations
from scripts.benchmark_xdm_r4d2 import BASE, COSTS, FROZEN
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4c3dag import Goal
from scripts.xdm_r4c3evidence import Plan
from scripts.xdm_r4d2 import Monitor, ResourceSnapshot, Slot
from scripts.xdm_r4d2d import EFFORTS, OFF, ON, Churn, Confusion, Promotion, candidates

TRACES = "benchmarks/xdm_r4d2d/traces.csv"
PINS = {
    **FROZEN,
    "scripts/xdm_r4d2.py": "eefc88c1e116fccdab54d886939582f9aa885d55455d271af1119cd2ac764bf9",
    "scripts/benchmark_xdm_r4d2.py": "c8297d99631e4839b57c223788979b2986fa03549757cc8784a7722782133039",
    "benchmarks/xdm_r4d2d/PROTOCOL.md": "2a755d1d2b2b127cc35944920b081f57a52f7cf07fec0a3d797429b947794e6a",
    TRACES: "c926363250f9780a36008ff84a8ed617c9361e3e7a372240018814aaffda6449",
}
MARGINS = (0, 50, 100, 250, 500, 1000)
BIASES = (-50, -25, -10, 0, 10, 25, 50, 100)


def _plan(op: Operation) -> Plan:
    f = next(f for f in fixtures(AREAS[0]) if f.host.goal is Goal.ADVICE and f.graph.form.operation is op)
    return Plan(f.graph, f.host, 1)


class Trial:
    """A private benchmark-only forecast stream; never receives post-hoc durations."""

    def __init__(self, op: Operation, margin: int, *, fixed: bool = False) -> None:
        self.plan = _plan(op)
        self.samples = observations(self.plan)
        self.monitor = Monitor(COSTS)
        self.fixed = fixed
        self.margin = margin

    def predict(self, frame: ResourceSnapshot) -> frozenset[str]:
        if not frame.valid():
            raise ValueError("malformed synthetic forecast")
        # These independent fixture clocks have one new sample per frame. Keep all
        # hard constraints, including slot denial, identical across counterfactuals.
        if self.fixed and frame.slot is not Slot.BLOCKED:
            frame = replace(frame, slot=Slot.READY, queue_ms=3900, transition_ms=0)
        frame = replace(frame, limits=replace(frame.limits, margin_ms=self.margin))
        update = self.monitor.observe(self.plan, self.plan.graph.form.scope, self.samples, frame.captured_at, frame)
        return candidates(update.result)


def _trace(name: str) -> Iterator[tuple[ResourceSnapshot, tuple[int, int]]]:
    with (ROOT / TRACES).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["trace"] != name:
                continue
            now = int(row["second"])
            snapshot = replace(BASE, version=now, captured_at=now, slot=Slot[row["slot"]],
                               queue_ms=int(row["queue_ms"]), transition_ms=int(row["transition_ms"]),
                               valid_through=now + int(row["horizon_s"]), reserved_mib=8192 - int(row["free_mib"]))
            yield snapshot, (int(row["observed_off_ms"]), int(row["observed_on_ms"]))


@dataclass
class PairedScore:
    paths: Confusion = field(default_factory=Confusion)
    frames: Churn = field(default_factory=Churn)
    hard_excluded: int = 0
    met_deadline: int = 0
    missed_deadline: int = 0
    missed_opportunity: int = 0
    cold_misses: int = 0


def paired(fixed: bool, margin: int) -> PairedScore:
    score = PairedScore()
    for name, op in (("span", Operation.SPAN), ("mean", Operation.MEAN)):
        trial = Trial(op, margin, fixed=fixed)
        chooser = Promotion(1)
        previous = None
        for now, (frame, elapsed) in zip(range(104, 128), _trace(name), strict=True):
            if frame.captured_at != now:
                raise ValueError("nonconsecutive synthetic trace")
            admitted = trial.predict(frame)
            choice = chooser.choose(admitted)
            score.frames.observe(previous, choice, admitted)
            previous = choice
            # Independent oracle for these fixtures; margins are not actual work.
            cutoff = (min(130, frame.valid_through) - now) * 1000
            allowed = frozenset(key for key, peak in ((OFF, 4096), (ON, 8192))
                                if frame.slot is not Slot.BLOCKED and peak <= 8192 - frame.reserved_mib)
            if any(ms <= 0 and key in allowed for key, ms in zip((OFF, ON), elapsed, strict=True)):
                raise ValueError("eligible effort lacks a synthetic observation")
            feasible = frozenset(key for key, ms in zip((OFF, ON), elapsed, strict=True)
                                 if key in allowed and ms <= cutoff)
            score.paths.score(allowed, admitted, feasible)
            score.hard_excluded += 2 - len(allowed)
            miss = choice is not None and choice not in feasible
            score.met_deadline += int(choice in feasible)
            score.missed_deadline += int(miss)
            score.cold_misses += int(miss and frame.slot in (Slot.EMPTY, Slot.RELEASING))
            score.missed_opportunity += int(choice is None and bool(feasible))
    return score


def sensitivity() -> dict[str, dict[str, dict[str, int]]]:
    """Sweep round-up latency perturbations independently of the prediction policy."""
    states = ((Slot.READY, 0, 0), (Slot.LOADING, 1300, 1300), (Slot.EMPTY, 0, 4200),
              (Slot.RELEASING, 1500, 5700))
    counts = {margin: {bias: Confusion() for bias in BIASES} for margin in MARGINS}
    for (slot, remaining, load), queue, horizon in product(states, (0, 300, 3000), range(1, 13)):
        frame = replace(BASE, captured_at=110, valid_through=110 + horizon, slot=slot,
                        queue_ms=queue, transition_ms=remaining)
        previous = EFFORTS
        for margin in MARGINS:
            admitted = Trial(Operation.MEAN, margin).predict(frame)
            if not admitted <= previous:
                raise ValueError("increasing margin created a path")
            previous = admitted
            for bias in BIASES:
                feasible = frozenset(key for key, base in ((OFF, 620), (ON, 2220))
                                     if ((base + queue + load) * (100 + bias) + 99) // 100 <= horizon * 1000)
                counts[margin][bias].score(EFFORTS, admitted, feasible)
    for bias in BIASES:
        prior = counts[0][bias]
        for row in counts.values():
            cell = row[bias]
            if cell.total != 288 or cell.fp > prior.fp or cell.fn < prior.fn:
                raise ValueError("inconsistent sensitivity counts")
            prior = cell
    return {str(m): {str(b): asdict(c) for b, c in row.items()} for m, row in counts.items()}


def stability_traces() -> dict[str, tuple[ResourceSnapshot, ...]]:
    """Twenty seconds per sequence, ending before the business deadline binds."""
    frames = tuple(replace(BASE, version=i + 1, captured_at=104 + i, valid_through=107 + i)
                   for i in range(20))
    return {
        "memory": tuple(replace(f, reserved_mib=(i + 1) % 2) for i, f in enumerate(frames)),
        "queue": tuple(replace(f, queue_ms=780 + i % 2) for i, f in enumerate(frames)),
        "sustained": tuple(replace(f, reserved_mib=int(i < 3 or 11 <= i < 14)) for i, f in enumerate(frames)),
        "interruptions": tuple(replace(f, slot=Slot.BLOCKED if i in (4, 10, 11, 17) else Slot.READY)
                               for i, f in enumerate(frames)),
    }


def stability() -> dict[str, dict[str, dict[str, int]]]:
    results = {}
    for name, frames in stability_traces().items():
        trial = Trial(Operation.SPAN, 0)
        stream = tuple(trial.predict(f) for f in frames)
        by_policy = {}
        for delay in (1, 2, 3):
            chooser = Promotion(delay)
            score = Churn()
            previous = None
            for admitted in stream:
                choice = chooser.choose(admitted)
                score.observe(previous, choice, admitted)
                previous = choice
            by_policy[str(delay)] = asdict(score)
        results[name] = by_policy
    return results


def report() -> dict[str, Any]:
    for path, pin in PINS.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    comparison = {"fixed": paired(True, 0), "dynamic": paired(False, 0), "dynamic_250": paired(False, 250)}
    sweep = sensitivity()
    stable = stability()
    zero = sweep["0"]["0"]
    checks = {
        "paired_counts": all(s.paths.total + s.hard_excluded == 96 and s.frames.covered + s.frames.gaps == 48
                             for s in comparison.values()),
        "selected_counts": all(s.met_deadline + s.missed_deadline == s.frames.covered for s in comparison.values()),
        "zero_bias": zero["fp"] == zero["fn"] == 0,
        "same_coverage": all(len({s["covered"] for s in group.values()}) == 1 for group in stable.values()),
    }
    return {"benchmark": "xdm-r4d2d", "synthetic_only": True, "pins": PINS,
            "paired": {key: asdict(value) for key, value in comparison.items()},
            "margin_ms_by_bias_pct": sweep, "stability": stable, "checks": checks,
            "contract_pass": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
