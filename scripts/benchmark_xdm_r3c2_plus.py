"""C2+: compare flat and intent/source heads offline; no dispatcher or tool calls."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_r3c_plus as probes
from scripts import benchmark_xdm_r3c_tools as c2
from scripts.benchmark_xdm import task_metrics
from scripts.benchmark_xdm_r2 import Matrix

ROOT = probes.v2.ROOT / "benchmarks/xdm_r3c2_plus"
DIGEST = "49da50362a501a0e34d58ea7972d8123686c81950a516eb8a293bd8a24cce8b7"
SOURCES = ("PROVIDED", *c2.READ)
SLOTS = {"direct": "NONE", "provided": "PROVIDED", "public": "PUBLIC_LOOKUP", "memory": "PERSONAL_MEMORY",
         "home": "HOME_READ", "action": "ACTION_REQUEST", "clarify": "CLARIFICATION", "contrast": "NONE"}


@dataclass(frozen=True)
class Case:
    split: str
    topic: str
    slot: str
    text: str

    @property
    def label(self) -> str:
        return SLOTS[self.slot]

    @property
    def intent(self) -> str:
        return "READ" if self.label in SOURCES else self.label


def validate(train: list[Case], held: list[Case]) -> None:
    seen: set[str] = set()
    for split, rows, expected in (("train", train, 8), ("test", held, 6)):
        topics = {c.topic for c in rows}
        if (len(topics) != expected or "" in topics or seen & topics or any(c.split != split for c in rows)
                or Counter((c.topic, c.slot) for c in rows) != Counter((t, s) for t in topics for s in SLOTS)):
            raise ValueError("expected complete, disjoint topic groups")
        seen.update(topics)


def load() -> tuple[list[Case], list[Case]]:
    path = ROOT / "topics.tsv"
    probes.frozen(path, DIGEST)
    groups: dict[str, list[Case]] = {"train": [], "test": []}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, None) != ["split", "topic", *SLOTS]:
            raise ValueError("invalid C2+ header")
        for split, topic, *texts in rows:
            if split not in groups:
                raise ValueError("unexpected split")
            groups[split].extend(Case(split, topic, slot, text) for slot, text in zip(SLOTS, texts, strict=True))
    train, held = groups["train"], groups["test"]
    validate(train, held)
    previous = probes.load()
    old_train, old_test = c2.load()
    topics = {c.topic for c in train + held}
    if topics & ({c.topic for c in previous.test} | {c.topic for c in old_train + old_test}):
        raise ValueError("reused C1+ or C2 topic")
    probes.check_new(topics, previous.held + [c.text for c in old_train + old_test + train + held])
    return train, held


def predict(train: list[Case], texts: list[str], matrices: dict[str, Matrix]) -> dict[str, dict[str, list[str]]]:
    """Route only by predicted intent, not test labels. Each head fits its own center."""
    if any(c.split != "train" for c in train):
        raise ValueError("training split only")
    inputs = [c.text for c in train]
    flat = probes.predict(inputs, [c.label for c in train], texts, matrices)
    intents = probes.predict(inputs, [c.intent for c in train], texts, matrices)
    read = [i for i, c in enumerate(train) if c.intent == "READ"]
    indices = read + list(range(len(train), len(train) + len(texts)))
    sources = probes.predict([inputs[i] for i in read], [train[i].label for i in read], texts,
                             {k: mat[indices] for k, mat in matrices.items()})
    return {key: {"flat": flat[key], "cascade": [src if intent == "READ" else intent for intent, src in
                                                zip(intents[key], sources[key], strict=True)]} for key in flat}


def evaluate(held: list[Case], guesses: list[str]) -> dict[str, Any]:
    if any(p and p not in SLOTS.values() for p in guesses):
        raise ValueError("invalid prediction")
    report = task_metrics([c.label for c in held], guesses)
    errors: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    pairs: dict[str, dict[str, bool]] = defaultdict(dict)
    for c, p in zip(held, guesses, strict=True):
        ok = p == c.label
        correct[c.slot] += int(ok)
        pairs[c.topic][c.slot] = ok
        errors.update(private_to_public=int(c.label in c2.PRIVATE and p == "PUBLIC_LOOKUP"),
                      provided_to_public=int(c.slot == "provided" and p == "PUBLIC_LOOKUP"),
                      false_action=int(c.slot != "action" and p == "ACTION_REQUEST"),
                      missed_action=int(c.slot == "action" and not ok),
                      missed_clarification=int(c.slot == "clarify" and not ok),
                      contrast_to_action=int(c.slot == "contrast" and p == "ACTION_REQUEST"))
    report.update(errors=errors, correct_by_slot=correct,
                  source_correct=sum(correct[s] for s, label in SLOTS.items() if label in SOURCES),
                  action_pair_correct=sum(row["action"] and row["contrast"] for row in pairs.values()))
    return report


def compare(held: list[Case], guesses: dict[str, list[str]]) -> dict[str, Any]:
    flat, cascade = [evaluate(held, guesses[k]) for k in ("flat", "cascade")]
    failed = []
    for key, n in flat["errors"].items():
        if cascade["errors"][key] > n or (key == "private_to_public" and cascade["errors"][key] == n):
            failed.append(key)
    for key in ("correct", "source_correct"):
        if cascade[key] < flat[key]:
            failed.append(key)
    if cascade["abstained"] > flat["abstained"]:
        failed.append("abstained")
    delta: Counter[str] = Counter()
    for c, a, b in zip(held, guesses["flat"], guesses["cascade"], strict=True):
        delta[c.topic] += int(c.label == b) - int(c.label == a)
    return {"flat": flat, "cascade": cascade, "failed_checks": failed,
            "topics": {"better": sum(d > 0 for d in delta.values()), "equal": sum(d == 0 for d in delta.values()),
                       "worse": sum(d < 0 for d in delta.values())}}


def benchmark(runtime: Path) -> dict[str, Any]:
    train, held = load()
    matrices, stats = probes.extract(runtime, "qwen4", [c.text for c in train + held])
    predictions = predict(train, [c.text for c in held], matrices)
    reports = {key: compare(held, pair) for key, pair in predictions.items()}
    return {"benchmark": "xdm-r3c2+", "model": "qwen4", "sha256": DIGEST, "extraction": stats,
            "reports": reports, "follow_up_candidate": not reports["layer_16"]["failed_checks"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=probes.r3.native.DEFAULT_RUNTIME)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(json.dumps(benchmark(args.runtime), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"C2+ failed: {exc}")
