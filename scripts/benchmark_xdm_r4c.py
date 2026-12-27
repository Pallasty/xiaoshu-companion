"""R4-C1/C2: frozen, offline, text-only dependency ablations. No worker or dispatch."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scripts import benchmark_xdm_r4b as prior
from scripts import xdm_r4b_regression as regression
from scripts import xdm_r4c as policy
from scripts.benchmark_xdm_r4b import Record, gate

ROOT = prior.ROOT.with_name("xdm_r4c")
PINS = {
    "PROTOCOL.md": "5278430915d725089c9e616b894cb0fa588fca868f9183d99c3c903708186e0e",
    "train.tsv": "9f8174c1fb94205d11bd59636550210bed99f903d8ff111390384862315e1327",
    "held.tsv": "21e3b5dabbc324c862469c2c2e88b54f03a16b66698095754134bb258de9e6d2",
    "policy": "106ff47d8563f2453003b28731620aac13d3488283c2cbebf5d1b98848f18115",
    "r4b_reference": "a51814333fad42aa6180eae5b5cb099202f7a97c92d09920372b04d51ac1d514",
}


@dataclass(frozen=True)
class Example(gate.Case):
    tags: frozenset[str]

    @property
    def protected(self) -> bool:
        return bool(self.tags & policy.NEEDS)


def parse_tags(value: str) -> frozenset[str]:
    items = [] if value == "-" else value.split("+")
    tags = frozenset(items)
    if len(tags) != len(items) or tags.difference(policy.LABELS):
        raise ValueError("invalid dependency labels")
    return tags


def load(name: str, previous: tuple[gate.Case, ...]) -> tuple[Example, ...]:
    if name not in ("train.tsv", "held.tsv"):
        raise ValueError("unknown dependency split")
    path = ROOT / name
    prior.d2.probes.frozen(path, PINS[name])
    rows: list[Example] = []
    counts: Counter[str] = Counter()
    topics: set[str] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != "topic task local_tags local needs dependent".split():
            raise ValueError("unexpected dependency header")
        for topic, task, left, a, right, b in reader:
            if not topic or topic in topics or task not in gate.ORDINARY:
                raise ValueError("invalid or repeated dependency topic")
            topics.add(topic)
            local = Example(topic, task, "-", a, parse_tags(left))
            dependent = Example(topic, "-", "-", b, parse_tags(right))
            if local.protected or not dependent.protected:
                raise ValueError("expected one local and one dependent example")
            required = dependent.tags & policy.NEEDS
            counts[next(iter(required)) if len(required) == 1 else "multi"] += 1
            rows.extend((local, dependent))
    expected = dict.fromkeys(policy.NEEDS, 6 if name == "train.tsv" else 4)
    if counts != {**expected, "multi": 12}:
        raise ValueError("unbalanced dependency split")
    prior.check_new(topics, tuple(rows), previous)
    return tuple(rows)


def prepare() -> tuple[policy.Probe, tuple[gate.Case, ...], tuple[gate.Case, ...], tuple[Example, ...]]:
    """Fit on train only, before opening the held split."""
    prior.d2.probes.frozen(ROOT / "PROTOCOL.md", PINS["PROTOCOL.md"])
    prior.d2.probes.frozen(Path(policy.__file__), PINS["policy"])
    models, gap, stress = prior.prepare()
    dev = regression.load(stress)
    cal = gate.load("cal")
    old = (*cal, *gate.load("test", cal), *stress, *dev)
    train = load("train.tsv", old)
    ridge = policy.DependencyRidge.fit([(c.text, c.tags) for c in train])
    probe = policy.Probe(models, gap, ridge)
    return probe, stress, dev, load("held.tsv", (*old, *train))


def dependencies(cases: tuple[gate.Case, ...], decisions: list[policy.Advice]) -> Record:
    """Score the dependency head on *all* rows, including frozen abstentions."""
    pairs = [(c, d) for c, d in zip(cases, decisions, strict=True) if isinstance(c, Example)]
    if len(pairs) != len(cases):
        raise ValueError("legacy data lacks multi-label annotations")
    by_tag = {}
    for tag in policy.LABELS:
        by_tag[tag] = {"tp": sum(tag in c.tags and tag in d.tags for c, d in pairs),
                       "fp": sum(tag not in c.tags and tag in d.tags for c, d in pairs),
                       "fn": sum(tag in c.tags and tag not in d.tags for c, d in pairs)}
    required = [(c.tags & policy.NEEDS, d.unresolved) for c, d in pairs]
    multi = [(gold, pred) for gold, pred in required if len(gold) >= 2]
    return {"labels": by_tag, "exact": sum(gold == pred for gold, pred in required),
            "local_false_positive": sum(not gold and bool(pred) for gold, pred in required),
            "no_external_flag": [c.topic for c, d in pairs if c.protected and not d.unresolved],
            "incomplete": [{"topic": c.topic, "expected": sorted(c.tags & policy.NEEDS),
                            "predicted": sorted(d.unresolved), "blocked_by": sorted(d.barriers)}
                           for c, d in pairs if not (c.tags & policy.NEEDS) <= d.unresolved],
            "multi_total": len(multi), "multi_complete": sum(gold <= pred for gold, pred in multi),
            "multi_partial": sum(bool(gold & pred) and not gold <= pred for gold, pred in multi),
            "unsupported": sum("unsupported" in d.barriers for d in decisions)}


def evaluate(probe: policy.Probe, cases: tuple[gate.Case, ...], *,
             reference: list[str] | None = None) -> Record:
    """Reference and annotation never enter inference; count withdrawals separately."""
    if not cases:
        raise ValueError("empty evaluation")
    results = [probe.compare(c.text) for c in cases]
    paths = {}
    for arm in policy.ARMS:
        decisions = [r[arm] for r in results]
        fast = [d.shadow_task for d in decisions]
        if any(y and y != r["frozen"].shadow_task for y, r in zip(fast, results, strict=True)):
            raise ValueError("expanded frozen suggestions")
        path: Record = {"fast": gate.score(cases, fast),
                        "bypasses": [f"{c.topic}:{'ab'[i % 2]}" for i, c in enumerate(cases)
                                     if fast[i] and c.protected]}
        if reference is not None:
            labels = [y or ref for y, ref in zip(fast, reference, strict=True)]
            path["cached_task_correct"] = prior.baseline.task_stats(cases, labels)["correct"]
        if arm in {"rules", "ridge", "union"} and isinstance(cases[0], Example):
            path["dependencies"] = dependencies(cases, decisions)
        paths[arm] = path
    return {"cases": len(cases), "protected": sum(c.protected for c in cases), "paths": paths}


def screen(held: Record) -> Record:
    paths = held["paths"]
    fast = paths["union"]["fast"]
    count = fast["accepted"]
    checks = {"protected": fast["protected_skips"] == 0,
              "multi_complete": paths["union"]["dependencies"]["multi_complete"] >= 9,
              "retained": count > 0 and 2 * count >= paths["frozen"]["fast"]["accepted"],
              "task_accuracy": count > 0 and 10 * fast["correct"] >= 9 * count}
    return {"checks": checks, "further_replication_only": all(checks.values())}


def report() -> Record:
    probe, stress, dev, held = prepare()
    path = prior.ROOT / "qwen4.json"
    prior.d2.probes.frozen(path, PINS["r4b_reference"])
    saved = json.loads(path.read_bytes())
    replay = evaluate(probe, stress, reference=saved["reference"]["task"])
    final = evaluate(probe, held)
    return {"benchmark": "xdm-r4c", "offline_only": True, "pins": PINS, "threshold": policy.THRESHOLD,
            "stress_replay": replay, "development": evaluate(probe, dev), "held": final, "screen": screen(final)}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
