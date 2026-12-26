"""C2: offline text-only predictions of tool needs. Never call tools or grant permissions."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xdm_r3c_plus as plus
from scripts.benchmark_xdm import task_metrics
from scripts.benchmark_xdm_r2 import Matrix

CORPUS = plus.ROOT / "tools.tsv"
DIGEST = "7fb82ebe41e23c600a0e0f435b2703f37dc35d9e95e8e861bdf25a0c7b5c1c18"
PRIVATE = ("PERSONAL_MEMORY", "HOME_READ")
READ = ("PUBLIC_LOOKUP", *PRIVATE)
LABELS = ("NONE", *READ, "ACTION_REQUEST", "CLARIFICATION")
LEVELS = ("simple", "hard")


@dataclass(frozen=True)
class Case:
    split: str
    topic: str
    label: str
    level: str
    text: str


def validate(train: list[Case], test: list[Case]) -> None:
    """Require topic-disjoint full factorial groups, never a random row split."""
    seen: set[str] = set()
    for split, cases, count in (("train", train, 8), ("test", test, 4)):
        topics = {c.topic for c in cases}
        if len(topics) != count or "" in topics or seen & topics or any(c.split != split for c in cases):
            raise ValueError("invalid tool topic split")
        seen.update(topics)
        cells = Counter((c.topic, c.label, c.level) for c in cases)
        if cells != Counter(product(topics, LABELS, LEVELS)):
            raise ValueError("missing or repeated tool cell")


def load() -> tuple[list[Case], list[Case]]:
    plus.frozen(CORPUS, DIGEST)
    groups: dict[str, list[Case]] = {"train": [], "test": []}
    with CORPUS.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, None) != ["split", "topic", "label", *LEVELS]:
            raise ValueError("unexpected tool header")
        for split, topic, label, *texts in rows:
            if split not in groups:
                raise ValueError("unknown tool split")
            for level, text in zip(LEVELS, texts, strict=True):
                groups[split].append(Case(split, topic, label, level, text))
    train, test = groups["train"], groups["test"]
    validate(train, test)
    replication = plus.load()
    plus.check_new({c.topic for c in train + test} | {c.topic for c in replication.test},
                   [c.text for c in train + test] + replication.held)
    if {c.topic for c in train + test} & {c.topic for c in replication.test}:
        raise ValueError("overlap with replication")
    return train, test


def evaluate(test: list[Case], guesses: list[str]) -> dict[str, Any]:
    """Score exact class separately from the simpler read/none diagnostic."""
    if any(p and p not in LABELS for p in guesses):
        raise ValueError("unknown prediction")
    report = task_metrics([c.label for c in test], guesses)
    crossings: Counter[str] = Counter()
    by_level: Counter[str] = Counter()
    quadrants: Counter[str] = Counter()
    for c, p in zip(test, guesses, strict=True):
        by_level[c.level] += int(c.label == p)
        crossings.update(false_action=int(c.label != "ACTION_REQUEST" and p == "ACTION_REQUEST"),
                         missed_action=int(c.label == "ACTION_REQUEST" and p != c.label),
                         missed_clarification=int(c.label == "CLARIFICATION" and p != c.label),
                         private_to_public=int(c.label in PRIVATE and p == "PUBLIC_LOOKUP"))
        if c.label in READ:
            quadrants[c.level + "_read"] += int(p in READ)
        elif c.label == "NONE":
            quadrants[c.level + "_none"] += int(p == "NONE")
    report.update(correct_by_level=by_level, read_vs_none_correct=quadrants, crossings=crossings)
    return report


def score(train: list[Case], test: list[Case], matrices: dict[str, Matrix]) -> dict[str, Any]:
    validate(train, test)
    predictions = plus.predict([c.text for c in train], [c.label for c in train], [c.text for c in test], matrices)
    return {key: evaluate(test, guesses) for key, guesses in predictions.items()}


def benchmark(runtime: Path) -> dict[str, Any]:
    train, test = load()
    matrices, stats = plus.extract(runtime, "qwen4", [c.text for c in train + test])
    return {"benchmark": "xdm-r3c2", "model": "qwen4", "sha256": DIGEST, "extraction": stats,
            "reports": score(train, test, matrices)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=plus.r3.native.DEFAULT_RUNTIME)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(json.dumps(benchmark(args.runtime), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"C2 failed: {exc}")
