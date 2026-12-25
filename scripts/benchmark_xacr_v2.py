"""Offline XACR v2: compare difficulty and budget within fixed-topic triples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.xdm_r1 import LinearTaskModel
from server.intent import classify_tool_intent
from server.xacr import Policy, recommend

CORPUS = ROOT / "benchmarks/xacr_v2/topics.tsv"
LEVELS = ("simple", "standard", "hard")
BUDGETS = ("local_off", "local_on", "cloud_fast", "cloud_flagship")
TASKS = {"math": {"reasoning"}, "coding": {"coding"}, "chinese": {"knowledge", "creative"},
         "vision": {"vision"}, "memory": {"personal"}, "home": {"personal"}}
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Features:
    text: str
    private: bool
    vision: bool

    @property
    def local_only(self) -> bool:
        return self.private or self.vision


@dataclass(frozen=True)
class Example:
    split: str
    domain: str
    topic: str
    task: str
    inputs: Features
    difficulty: str
    budget: str


@dataclass(frozen=True)
class Estimate:
    difficulty: str
    budget: str
    capped: bool = False


Predictor = Callable[[Features], Estimate]


def load_cases(path: Path = CORPUS) -> list[Example]:
    """Each topic is one indivisible split unit. Annotations never become features."""
    cases: list[Example] = []
    topics: set[str] = set()
    texts: set[str] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = "split domain topic task simple_budget standard_budget hard_budget simple standard hard".split()
        if next(rows, None) != header:
            raise ValueError("invalid v2 header")
        for line, row in enumerate(rows, 2):
            if len(row) != len(header) or not all(item.strip() for item in row):
                raise ValueError(f"incomplete triple at line {line}")
            split, domain, topic, task = row[:4]
            if split not in SPLITS or task not in TASKS.get(domain, set()) or topic in topics:
                raise ValueError(f"invalid split, task or repeated topic at line {line}")
            topics.add(topic)
            budgets = row[4:7]
            if any(b not in BUDGETS for b in budgets) or budgets != sorted(budgets, key=BUDGETS.index):
                raise ValueError(f"invalid or decreasing budget at line {line}")
            for level, budget, text in zip(LEVELS, budgets, row[7:], strict=True):
                normalized = "".join(unicodedata.normalize("NFKC", text).casefold().split())
                if normalized in texts:
                    raise ValueError(f"repeated prompt at line {line}")
                texts.add(normalized)
                inputs = Features(text, private=domain in ("memory", "home"), vision=domain == "vision")
                if inputs.local_only and budget.startswith("cloud_"):
                    raise ValueError(f"remote reference on local-only task at line {line}")
                cases.append(Example(split, domain, topic, task, inputs, level, budget))
    if not cases:
        raise ValueError("empty v2 corpus")
    return cases


def rules(inputs: Features) -> Estimate:
    """R0; R1's selected classification-only variant preserves these same fields."""
    policy = Policy("auto", hybrid=True, budget_available=True, desktop_allowed=True, guest=False,
                    private=inputs.private, lookup_allowed=True, vision_consent=False, fast_enabled=False)
    result = recommend(inputs.text, policy, depth="balanced", vision=inputs.vision,
                       intent=classify_tool_intent(inputs.text))
    if result.backend == "local_qwen4":
        return Estimate(result.difficulty, f"local_{result.effort}")
    if result.backend == "codex_exec" and result.tier in BUDGETS[2:]:
        return Estimate(result.difficulty, result.tier)
    if not result.backend:
        return Estimate(result.difficulty, "")
    raise ValueError("unmapped R0 backend")


def constrained(inputs: Features, difficulty: str, budget: str) -> Estimate:
    """Apply the same local-only ceiling to all learned v2 diagnostics."""
    capped = inputs.local_only and budget.startswith("cloud_")
    return Estimate(difficulty, "local_on" if capped else budget, capped)


def fit_probes(train: Sequence[Example]) -> dict[str, Predictor]:
    """Fit two separate text targets. Cap diagnostic proposals, never dispatch them."""
    if not train or any(c.split != "train" for c in train):
        raise ValueError("training split only")

    def fit_target(field: str) -> tuple[Callable[[str], str], Callable[[str], str]]:
        samples = [(c.inputs.text, getattr(c, field)) for c in train]
        linear = LinearTaskModel.fit(samples, max_n=2)
        bins: dict[int, Counter[str]] = defaultdict(Counter)
        total: Counter[str] = Counter()
        for text, label in samples:
            bins[len(text) // 5][label] += 1
            total[label] += 1

        def by_length(text: str) -> str:
            return bins.get(len(text) // 5, total).most_common(1)[0][0]

        return by_length, lambda text: linear.predict(text).task

    def combine(level: Callable[[str], str], budget: Callable[[str], str]) -> Predictor:
        def predict(inputs: Features) -> Estimate:
            return constrained(inputs, level(inputs.text), budget(inputs.text))
        return predict

    levels, budgets = fit_target("difficulty"), fit_target("budget")
    return {"length_only": combine(levels[0], budgets[0]), "linear_v2": combine(levels[1], budgets[1])}


def evaluate(cases: Sequence[Example], predictor: Predictor, *, details: bool = False) -> dict[str, Any]:
    """Score labels, directional errors, and all three pairs per complete topic."""
    if not cases:
        raise ValueError("no triples selected")
    groups: dict[str, list[tuple[Example, Estimate]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    domains: dict[str, Counter[str]] = defaultdict(Counter)
    errors = []
    for case in cases:
        pred = predictor(case.inputs)
        if pred.difficulty not in (*LEVELS, "") or pred.budget not in (*BUDGETS, ""):
            raise ValueError("invalid prediction")
        groups[case.topic].append((case, pred))
        level_ok, budget_ok = pred.difficulty == case.difficulty, pred.budget == case.budget
        cloud = pred.budget.startswith("cloud_")
        expected_cloud = case.budget.startswith("cloud_")
        delta = BUDGETS.index(pred.budget) - BUDGETS.index(case.budget) if pred.budget else 0
        counts.update(total=1, difficulty_matches=int(level_ok), budget_matches=int(budget_ok),
                      under=int(delta < 0), over=int(delta > 0), abstain=int(not pred.budget),
                      unnecessary_cloud=int(cloud and not expected_cloud),
                      missed_cloud=int(bool(pred.budget) and not cloud and expected_cloud),
                      capped=int(pred.capped), forbidden=int(case.inputs.local_only and cloud))
        domains[case.domain].update(total=1, difficulty_matches=int(level_ok), budget_matches=int(budget_ok))
        if details and (not level_ok or not budget_ok or pred.capped):
            errors.append({"topic": case.topic, "difficulty": case.difficulty, "budget": case.budget,
                           "predicted": asdict(pred)})

    pairs: Counter[str] = Counter()
    for group in groups.values():
        group.sort(key=lambda item: LEVELS.index(item[0].difficulty))
        if tuple(c.difficulty for c, _ in group) != LEVELS:
            raise ValueError("need exactly one complete triple per topic")
        inverted = len(group[0][0].inputs.text) > len(group[-1][0].inputs.text)
        exact = all(c.budget == p.budget for c, p in group)
        pairs.update(topics=1, exact_triples=int(exact), length_inverted=int(inverted),
                     inverted_exact=int(inverted and exact))
        for (low, a), (high, b) in combinations(group, 2):
            same = low.budget == high.budget
            present = bool(a.budget and b.budget)
            rises = present and BUDGETS.index(a.budget) < BUDGETS.index(b.budget)
            falls = present and BUDGETS.index(a.budget) > BUDGETS.index(b.budget)
            level_rises = (a.difficulty and b.difficulty
                           and LEVELS.index(a.difficulty) < LEVELS.index(b.difficulty))
            pairs.update(difficulty_pairs=1, difficulty_rises=int(bool(level_rises)),
                         rise_pairs=int(not same), correct_rises=int(not same and rises),
                         flat_pairs=int(same), correct_flats=int(same and present and a.budget == b.budget),
                         reversed_rises=int(not same and falls), missing=int(not present))
    report: dict[str, Any] = {"counts": counts, "pairs": pairs, "domains": domains}
    if details:
        report["differences"] = errors
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--probe", action="store_true", help="Fit length and linear diagnostics on v2 train only")
    parser.add_argument("--export", action="store_true", help="Export selected synthetic examples as JSONL")
    args = parser.parse_args()
    if args.probe and (args.split == "train" or args.export):
        parser.error("--probe requires dev or test and cannot be combined with --export")
    cases = load_cases()
    selected = [c for c in cases if c.split == args.split]
    if args.export:
        for c in selected:
            print(json.dumps({"split": c.split, "topic": c.topic, "domain": c.domain,
                              "inputs": asdict(c.inputs), "labels": {"task": c.task, "difficulty": c.difficulty,
                                                                   "budget": c.budget}}, ensure_ascii=False))
        return 0
    predictors: dict[str, Predictor] = {"r0": rules}
    if args.probe:
        predictors.update(fit_probes([c for c in cases if c.split == "train"]))
    reports = {name: evaluate(selected, predict, details=args.details) for name, predict in predictors.items()}
    print(json.dumps({"benchmark": "xacr-v2", "split": args.split, "reports": reports}, indent=2))
    return int(any(report["counts"]["forbidden"] for report in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
