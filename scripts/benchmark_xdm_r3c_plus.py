"""XDM-R3C1+: fixed shallow-vs-middle replication on unseen paired topics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xacr as v1
from scripts import benchmark_xacr_v2 as v2
from scripts import benchmark_xdm_r3c as scan
from scripts.benchmark_xdm_r3c import r2, r3
from scripts.xdm_r1 import LinearTaskModel

ROOT = v2.ROOT / "benchmarks/xdm_r3c2"
REPLICATION = ROOT / "replication.tsv"
DIGEST = "d517ddd4b12742e895b3f209a448cbdeb1b505ca9c79cd91a7792e1e8ae3d314"
TAPS = {"qwen4": (16, 20), "muse": ()}  # default two-tap extraction for Muse


def frozen(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"frozen corpus changed: {path.name}")


def check_new(topics: set[str], texts: list[str]) -> None:
    """Old prompts enter only the duplicate filter, never the held predictions."""
    old = v1.load_cases()
    prior = v2.load_cases() + v2.load_cases(v2.ROOT / "benchmarks/xacr_v2_1/topics.tsv")
    used = {c.key.rsplit("-", 1)[0] for c in old} | {c.topic for c in prior}
    if topics & used:
        raise ValueError("reused topic")
    previous = [c.text for c in old] + [c.inputs.text for c in prior] + scan.load().rewrites
    previous += (v2.ROOT / "benchmarks/xacr_v2_1/lookup.txt").read_text().splitlines()

    def normalize(text: str) -> str:
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    seen = {normalize(t) for t in previous}
    for text in texts:
        key = normalize(text)
        if not key or key in seen:
            raise ValueError("empty or repeated prompt")
        seen.add(key)


@dataclass(frozen=True)
class Replication:
    train: list[v2.Example]
    test: list[v2.Example]
    rewrites: list[str]

    @property
    def held(self) -> list[str]:
        return [c.inputs.text for c in self.test] + self.rewrites


def load() -> Replication:
    frozen(v2.CORPUS, scan.FROZEN[v2.CORPUS])
    frozen(REPLICATION, DIGEST)
    train = [c for c in v2.load_cases() if c.split == "train"]
    test, rewrites = [], []
    domains: Counter[str] = Counter()
    topics: set[str] = set()
    with REPLICATION.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, None) != ["domain", "topic", "task", *v2.LEVELS, *(f"{x}_alt" for x in v2.LEVELS)]:
            raise ValueError("unexpected replication header")
        for domain, topic, task, *texts in rows:
            if (not topic or topic in topics or task not in v2.TASKS.get(domain, set()) or len(texts) != 6):
                raise ValueError("invalid topic or incomplete rewrite triple")
            topics.add(topic)
            domains[domain] += 1
            for level, text in zip(v2.LEVELS, texts[:3], strict=True):
                features = v2.Features(text, domain in ("home", "memory"), domain == "vision")
                test.append(v2.Example("test", domain, topic, task, features, level, ""))
            rewrites.extend(texts[3:])
    if domains != dict.fromkeys(v2.TASKS, 2) or len(train) != 144:
        raise ValueError("unexpected replication split")
    data = Replication(train, test, rewrites)
    check_new(topics, data.held)
    return data


def extract(runtime: Path, name: str, texts: list[str]) -> tuple[dict[str, r2.Matrix], dict[str, Any]]:
    layers = TAPS[name]
    raw = r3.extract(runtime, name, texts, layers=layers)
    features, stats = r3.unpack(name, raw, len(texts), layers=layers)
    middle = {"qwen4": 20, "muse": 26}[name]
    if stats["tap_index"] != middle:
        raise ValueError("unexpected middle layer")
    mats = {f"layer_{middle}": features["middle"], "final": features["final"]}
    if layers:
        mats = {"layer_16": features["layer_16"], **mats}
    if any(np.array_equal(a, b) for a, b in combinations(mats.values(), 2)):
        raise ValueError("repeated tap matrix")
    return mats, stats


def predict(train: list[str], labels: list[str], held: list[str],
            matrices: dict[str, r2.Matrix]) -> dict[str, list[str]]:
    """Fit one text target without accepting held labels or topic metadata."""
    n = len(train)
    if not n or not held or set(train).intersection(held):
        raise ValueError("expected disjoint nonempty splits")
    linear = LinearTaskModel.fit(zip(train, labels, strict=True), max_n=2)
    results = {"linear": [linear.predict(t).task for t in held]}
    for key, mat in matrices.items():
        if len(mat) != n + len(held):
            raise ValueError("misaligned features")
        fit = r2.unit(mat[:n])
        center = fit.mean(axis=0)
        results[key] = r2.linear_head(r2.unit(fit - center), labels, r2.unit(r2.unit(mat[n:]) - center))
    return results


def compare(reports: dict[str, scan.Metrics]) -> dict[str, Any]:
    a, b = reports["layer_16"], reports["layer_20"]
    delta = {key: a[key] - b[key] for key in scan.SCREEN}
    failed = [key for key, gap in delta.items() if gap < -1]
    if a["difficulty"] <= reports["linear"]["difficulty"]:
        failed.append("difficulty_vs_linear")
    return {"delta_16_minus_20": delta, "failed": failed, "passed": not failed}


def score(data: Replication, matrices: dict[str, r2.Matrix]) -> dict[str, Any]:
    if any(c.split != "train" for c in data.train) or any(c.split != "test" for c in data.test):
        raise ValueError("expected train and test only")
    train = [c.inputs.text for c in data.train]
    tasks, levels = [predict(train, [getattr(c, field) for c in data.train], data.held, matrices)
                     for field in ("task", "difficulty")]
    reports = {key: scan.metrics(data.test, tasks[key], levels[key]) for key in tasks}
    result: dict[str, Any] = {"reports": reports}
    if "layer_16" in levels:
        n = len(data.test)
        wins = ties = losses = 0
        for i in range(0, n, 3):
            a, b = [sum(row[j] == row[j + n] == data.test[j].difficulty for j in range(i, i + 3))
                    for row in (levels["layer_16"], levels["layer_20"])]
            wins += a > b
            ties += a == b
            losses += a < b
        result["comparison"] = compare(reports)
        result["comparison"]["both_difficulty_topics"] = {"wins": wins, "ties": ties, "losses": losses}
    return result


def benchmark(runtime: Path, name: str) -> dict[str, Any]:
    data = load()
    matrices, stats = extract(runtime, name, [c.inputs.text for c in data.train] + data.held)
    return {"benchmark": "xdm-r3c1+", "model": name, "train_sha256": scan.FROZEN[v2.CORPUS],
            "test_sha256": DIGEST, "extraction": stats, **score(data, matrices)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=r3.native.DEFAULT_RUNTIME)
    parser.add_argument("--model", required=True, choices=TAPS)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(json.dumps(benchmark(args.runtime, args.model), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"C1+ failed: {exc}")
