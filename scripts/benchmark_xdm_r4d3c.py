"""Reproducible synthetic, partitioned trials for D3C. No hardware measurements."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any

from scripts.benchmark_xdm_r4c3dag import ROOT
from scripts.benchmark_xdm_r4c3evidence import observations
from scripts.benchmark_xdm_r4d2 import BASE, COSTS
from scripts.benchmark_xdm_r4d2d import _plan
from scripts.benchmark_xdm_r4d3 import PINS
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4d2 import Slot
from scripts.xdm_r4d2d import EFFORTS, OFF, ON
from scripts.xdm_r4d3 import Advisor, Decision, Phase
from scripts.xdm_r4d3c import Calibration, Method, Sample, Split, Workload

FROZEN = {
    **PINS,
    "scripts/xdm_r4d3.py": "d0406dadeb6ff1813c67a4dd5e394271a48ce842bb96a85092eb35556d0b8e4d",
    "scripts/benchmark_xdm_r4d3.py": "c9afb60205803b5de59d9716fef73a6ca6992c3148f0ddd7904ee2fd7b687fad",
    "benchmarks/xdm_r4d3c/PROTOCOL.md": "8dcac10166f8fe273a41857036b9f40516d8b05838ec0a29f5a91e5c59942934",
}
SEED = 43030
SIZES = {Split.FIT: 64, Split.CALIBRATION: 32, Split.DEVELOPMENT: 16, Split.EVALUATION: 32}
SLOTS = (Slot.READY, Slot.LOADING, Slot.EMPTY, Slot.RELEASING)


@dataclass(frozen=True, slots=True)
class Case:
    sample: Sample
    now: int
    horizon: int

    @property
    def cutoff_ms(self) -> int:
        return min(130 - self.now, self.horizon) * 1000


def _case(split: Split, slot: Slot, queue: int, design: random.Random, noise: random.Random) -> Case:
    transition = design.randint(100, 4000) if slot in (Slot.LOADING, Slot.RELEASING) else 0
    work = Workload(slot, queue, transition)
    # Synthetic contention shared by a pair, plus per-effort jitter and a heavy tail.
    cold = slot in (Slot.EMPTY, Slot.RELEASING)
    overhead = 4200 * cold + transition + queue
    jitter = 70 + queue // 18 + transition // 24 + 160 * cold
    bias = queue // 9 + transition // 15 + 210 * cold - 60
    shared = noise.randint(-jitter, jitter)
    if noise.randrange(12) == 0:
        shared += noise.randint(250, 1450)
    off = overhead + 620 + bias + shared + noise.randint(-75, 100)
    on = overhead + 2220 + bias + shared + noise.randint(-220, 440)
    return Case(Sample(split, work, off, on), design.randint(118, 125), design.randint(1, 13))


def partitions() -> dict[Split, tuple[Case, ...]]:
    """Separate design and label streams; disjoint queues per slot across all splits."""
    queues = random.Random(SEED)
    pools = {(slot, low): iter(queues.sample(range(low, low + 2000), sum(SIZES.values())))
             for slot in SLOTS for low in (1, 2001)}
    result = {}
    for i, (split, size) in enumerate(SIZES.items()):
        design, noise = random.Random(SEED + 10 + i), random.Random(SEED + 20 + i)
        result[split] = tuple(_case(split, slot, next(pool), design, noise)
                              for (slot, _low), pool in pools.items() for _ in range(size))
    design, noise = random.Random(SEED + 30), random.Random(SEED + 40)
    result[Split.STRESS] = tuple(_case(Split.STRESS, slot, queue, design, noise)
                                 for slot in SLOTS for queue in range(4100, 5700, 100))
    return result


def _digest(rows: tuple[Case, ...]) -> str:
    packed = []
    for row in rows:
        s = row.sample
        packed.append((s.split.value, s.work.slot.value, s.work.queue_ms, s.work.transition_ms,
                       row.now, row.horizon, s.off_ms, s.on_ms))
    return hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest()


def _advice(work: Workload, now: int, horizon: int) -> Decision:
    plan = _plan(Operation.MEAN)
    frame = replace(BASE, slot=work.slot, queue_ms=work.queue_ms, transition_ms=work.transition_ms,
                    captured_at=now, valid_through=now + horizon, limits=replace(BASE.limits, margin_ms=0))
    decision = Advisor(COSTS).observe(plan, plan.graph.form.scope, observations(plan), now, frame)
    if decision.execution_authorized is not False or decision.phase is Phase.CLOSED:
        raise ValueError("unexpected upstream outcome")
    return decision


@dataclass
class Stats:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    covered: int = 0
    margin_sum: int = 0
    sources: Counter[str] = field(default_factory=Counter)

    def record(self, admit: bool, fits: bool, covered: bool, margin: int, source: str) -> None:
        self.tp += int(admit and fits)
        self.fp += int(admit and not fits)
        self.fn += int(not admit and fits)
        self.tn += int(not admit and not fits)
        self.covered += int(covered)
        self.margin_sum += margin
        self.sources[source] += 1

    def summary(self) -> dict[str, Any]:
        n = self.tp + self.fp + self.fn + self.tn
        return {"n": n, "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "loss_3fp_fn": 3 * self.fp + self.fn, "covered": self.covered,
                "mean_margin_ms": round(self.margin_sum / n, 2), "sources": dict(self.sources)}


def evaluate(model: Calibration, rows: tuple[Case, ...]) -> dict[str, Any]:
    totals = {method.value: Stats() for method in Method}
    groups: dict[str, dict[str, Stats]] = defaultdict(lambda: {m.value: Stats() for m in Method})
    for row in rows:
        work = row.sample.work
        decision = _advice(work, row.now, row.horizon)
        upstream = {score.key for score in decision.scores}
        for method in Method:
            kept = model.screen(decision, method, work)
            if not kept <= upstream <= EFFORTS:
                raise ValueError("shadow screening expanded candidates")
            for key in (OFF, ON):
                margin = model.reserve(method, work, key)
                upper = work.nominal(key) + margin.ms
                if margin.ms < 0 or (key in kept) != (upper <= row.cutoff_ms):
                    raise ValueError("inconsistent deadline or reserve")
                # Labels never enter the forecast or eligibility APIs.
                elapsed = row.sample.off_ms if key == OFF else row.sample.on_ms
                group = f"{work.slot.value}:{key.split(':')[-1]}"
                for stats in (totals[method.value], groups[group][method.value]):
                    stats.record(key in kept, elapsed <= row.cutoff_ms, elapsed <= upper, margin.ms, margin.source)
    return {"methods": {m: stats.summary() for m, stats in totals.items()},
            "groups": {g: {m: [s.fp, s.fn, s.covered] for m, s in group.items()} for g, group in groups.items()}}


def report() -> dict[str, Any]:
    for path, pin in FROZEN.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"frozen input changed: {path}")
    data = partitions()
    model = Calibration.fit(tuple(r.sample for r in data[Split.FIT]),
                            tuple(r.sample for r in data[Split.CALIBRATION]))
    results = {s.value: evaluate(model, data[s]) for s in (Split.DEVELOPMENT, Split.EVALUATION, Split.STRESS)}
    checks = {
        "paired_partitions": [len(data[s]) for s in Split] == [512, 256, 128, 256, 64]
                             and all(r.sample.split is s for s in Split for r in data[s]),
        "disjoint": len({r.sample.work for rows in data.values() for r in rows}) == sum(map(len, data.values())),
        "calibrated_groups": len(model.quantiles) == len(model.corrections) == 8,
        "counts": all(row["n"] == 2 * len(data[s]) for s in (Split.DEVELOPMENT, Split.EVALUATION, Split.STRESS)
                      for row in results[s.value]["methods"].values()),
        "stress_fallback": all(results["stress"]["methods"][m.value]["sources"] == {"out_of_domain": 128}
                               for m in (Method.GROUP, Method.RIDGE)),
    }
    return {"benchmark": "xdm-r4d3c", "synthetic_only": True, "pins": FROZEN, "seed": SEED,
            "partitions": {s.value: {"pairs": len(rows), "sha256": _digest(rows)} for s, rows in data.items()},
            "calibration_ms": {f"{s.value}:{k}": {"group": model.quantiles[s, k],
                                                "ridge_correction": model.corrections.get((s, k))}
                               for s, k in model.quantiles},
            "group_columns": ["fp", "fn", "covered"], "results": results,
            "checks": checks, "contract_pass": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
