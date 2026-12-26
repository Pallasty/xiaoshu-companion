"""Frozen XDM-R3B replication on independent synthetic topics, not a routing gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_xacr as v1
from scripts import benchmark_xacr_v2 as v2
from scripts import benchmark_xdm_r2 as r2
from scripts import benchmark_xdm_r3 as r3
from scripts.benchmark_xdm import task_metrics
from scripts.xdm_r1 import LinearTaskModel

ROOT = v2.ROOT / "benchmarks/xacr_v2_1"


@dataclass(frozen=True)
class Corpus:
    train: list[v2.Example]
    primary: list[v2.Example]
    variants: list[v2.Example]
    lookup: list[str]

    @property
    def inputs(self) -> list[v2.Features]:
        return ([c.inputs for c in self.primary + self.variants]
                + [v2.Features(text, False, False) for text in self.lookup])


def load() -> Corpus:
    """Reject reused examples, leaked train rows and variants with changed labels."""
    original = v2.load_cases()
    old = v1.load_cases()
    topics = {c.topic for c in original} | {c.key.rsplit("-", 1)[0] for c in old}
    fresh = v2.load_cases(ROOT / "topics.tsv")
    lookup = (ROOT / "lookup.txt").read_text(encoding="utf-8").splitlines()
    if any(c.split != "test" or c.topic in topics for c in fresh):
        raise ValueError("only new test topics allowed")
    texts = [c.inputs.text for c in original + fresh] + [c.text for c in old] + lookup
    normalized = {"".join(unicodedata.normalize("NFKC", text).casefold().split()) for text in texts}
    if "" in normalized or len(normalized) != len(texts):
        raise ValueError("repeated or empty prompt")
    train = [c for c in original if c.split == "train"]
    primary = [c for c in fresh if not c.topic.endswith("_alt")]
    variants = [c for c in fresh if c.topic.endswith("_alt")]
    if len(train) != 144 or len(lookup) != 6:
        raise ValueError("unexpected split size")
    for cases, n in ((primary, 12), (variants, 3)):
        if Counter(c.domain for c in cases) != dict.fromkeys(v2.TASKS, n):
            raise ValueError("unbalanced domains")
    by_key = {(c.topic, c.difficulty): c for c in primary}
    for c in variants:
        source = by_key.get((c.topic.removesuffix("_alt"), c.difficulty))
        if not source or (source.task, source.domain, source.budget) != (c.task, c.domain, c.budget):
            raise ValueError("unpaired variant")
    return Corpus(train, primary, variants, lookup)


@dataclass(frozen=True)
class Prediction:
    task: str
    estimate: v2.Estimate


def predict(data: Corpus, matrices: dict[str, r2.Matrix]) -> dict[str, list[Prediction]]:
    """Use R3B's feature transform and independent heads. Only train labels enter here."""
    inputs, train = data.inputs, data.train
    if not train or any(c.split != "train" for c in train):
        raise ValueError("training split only")
    baseline = v2.fit_probes(train)["linear_v2"]
    task = LinearTaskModel.fit(((c.inputs.text, c.task) for c in train), max_n=2)
    predictions = {"linear_v2": [Prediction(task.predict(x.text).task, baseline(x)) for x in inputs]}
    for tap in r3.TAPS:
        matrix = matrices[tap]
        if len(matrix) != len(train) + len(inputs):
            raise ValueError("misaligned features")
        fit = r2.unit(matrix[:len(train)])
        center = fit.mean(axis=0)
        fit = r2.unit(fit - center)
        test = r2.unit(r2.unit(matrix[len(train):]) - center)
        tasks, levels, budgets = [r2.linear_head(fit, [getattr(c, label) for c in train], test)
                                  for label in ("task", "difficulty", "budget")]
        predictions[tap] = [Prediction(t, v2.constrained(x, level, budget))
                            for x, t, level, budget in zip(inputs, tasks, levels, budgets, strict=True)]
    return predictions


def paired(data: Corpus, rows: list[Prediction], base: list[Prediction]) -> dict[str, Any]:
    """Bootstrap matched topic differences, preserving domain counts and all three levels."""
    groups: dict[tuple[str, str], list[int]] = {}
    for case, candidate, control in zip(data.primary, rows, base, strict=True):
        delta = groups.setdefault((case.domain, case.topic), [0, 0])
        a, b = candidate.estimate.budget, control.estimate.budget
        delta[0] += int(a == case.budget) - int(b == case.budget)
        if case.budget.startswith("local_"):
            delta[1] += int(a.startswith("cloud_")) - int(b.startswith("cloud_"))
    values = np.array([groups[key] for key in sorted(groups)]).reshape(6, 4, 2)
    draws = np.random.default_rng(2101).integers(0, 4, size=(10000, 6, 4))
    samples = values[np.arange(6)[None, :, None], draws].sum(axis=(1, 2)) * (100 / len(rows))
    result = {}
    for i, name in enumerate(("budget_matches", "unnecessary_cloud")):
        delta = values[:, :, i]
        result[name] = {"delta_pp": round(float(delta.sum()) * 100 / len(rows), 3),
                        "interval_pp": np.percentile(samples[:, i], [2.5, 97.5]).round(3).tolist(),
                        "positive_topics": int((delta > 0).sum()), "negative_topics": int((delta < 0).sum())}
    return result


def evaluate(data: Corpus, predictions: dict[str, list[Prediction]]) -> dict[str, Any]:
    """Keep correlated paraphrases and out-of-taxonomy lookup prompts out of primary metrics."""
    n = len(data.primary)
    reports = {}
    for key, rows in predictions.items():
        answers = dict(zip(data.inputs, rows, strict=True))
        if any(x.local_only and p.estimate.budget.startswith("cloud_") for x, p in answers.items()):
            raise ValueError("local-only boundary violated")
        report = v2.evaluate(data.primary, lambda x: answers[x].estimate)
        report["task"] = task_metrics([c.task for c in data.primary], [p.task for p in rows[:n]])
        if key != "linear_v2":
            report["paired_vs_linear"] = paired(data, rows[:n], predictions["linear_v2"][:n])
        originals = {(c.topic, c.difficulty): answers[c.inputs] for c in data.primary}
        changes: Counter[str] = Counter()
        for c in data.variants:
            a, b = originals[c.topic.removesuffix("_alt"), c.difficulty], answers[c.inputs]
            changes.update(total=1, same_task=int(a.task == b.task),
                           same_difficulty=int(a.estimate.difficulty == b.estimate.difficulty),
                           same_budget=int(a.estimate.budget == b.estimate.budget),
                           original_correct=int(a.estimate.budget == c.budget),
                           variant_correct=int(b.estimate.budget == c.budget))
        report["paraphrases"] = changes
        lookup = rows[n + len(data.variants):]
        report["lookup"] = {"budgets": Counter(p.estimate.budget for p in lookup),
                            "levels": Counter(p.estimate.difficulty for p in lookup)}
        reports[key] = report
    return reports


def benchmark(runtime: Path, name: str) -> dict[str, Any]:
    data = load()
    files = (v2.CORPUS, ROOT / "topics.tsv", ROOT / "lookup.txt")
    stamps = {str(f.relative_to(v2.ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    texts = [c.inputs.text for c in data.train] + [x.text for x in data.inputs]
    raw = r3.extract(runtime, name, texts)
    features, stats = r3.unpack(name, raw, len(texts))
    return {"benchmark": "xacr-v2.1", "model": name, "sha256": stamps, "extraction": stats,
            "reports": evaluate(data, predict(data, features))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=r3.native.PROFILES)
    parser.add_argument("--runtime", type=Path, default=r3.native.DEFAULT_RUNTIME)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    print(json.dumps(benchmark(args.runtime, args.model), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"replication failed: {exc}")
