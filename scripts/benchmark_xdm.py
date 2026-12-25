"""Compare text-only XDM-R1 and policy-constrained R1 against XACR-R0 offline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_xacr import Example, evaluate, load_cases
from scripts.xdm_r1 import LinearTaskModel
from server.xacr import Policy, ShadowDecision, recommend


@dataclass(frozen=True)
class Hybrid:
    """Use ordinary task hints only; a disabled threshold or weak hint leaves R0 intact."""

    model: LinearTaskModel
    threshold: float | None
    allow_route_change: bool

    def __call__(self, text: str, policy: Policy, *, depth: str = "balanced", vision: bool = False,
                 intent: str | None = None, force_deep: bool = False) -> ShadowDecision:
        hint = ""
        if self.threshold is not None:
            prediction = self.model.predict(text)
            if prediction.margin >= self.threshold:
                hint = prediction.task
        result = recommend(text, policy, depth=depth, vision=vision, intent=intent,
                           force_deep=force_deep, task_hint=hint)
        if not self.allow_route_change and hint:
            # Classification-only control: preserve every R0 routing/budget field.
            baseline = recommend(text, policy, depth=depth, vision=vision, intent=intent, force_deep=force_deep)
            result = replace(baseline, task=result.task)
        return replace(result, version="xdm-r1-shadow-v1")


def task_metrics(truth: Sequence[str], predictions: Sequence[str]) -> dict[str, Any]:
    """Macro F1 averages over labels represented in the selected split."""
    if not truth:
        raise ValueError("empty evaluation split")
    counts = Counter(zip(truth, predictions, strict=True))
    support, predicted = Counter(truth), Counter(predictions)
    f1 = {task: 2 * counts[task, task] / (support[task] + predicted[task]) for task in sorted(support)}
    return {
        "total": len(truth), "correct": sum(counts[t, t] for t in support),
        "abstained": predicted[""], "macro_f1": round(sum(f1.values()) / len(f1), 6),
        "confusions": {f"{t}->{p or 'abstain'}": n for (t, p), n in sorted(counts.items()) if t != p},
    }


def _tasks(cases: Sequence[Example], report: dict[str, Any]) -> dict[str, Any]:
    # Reconstruct task labels from the benchmark's mismatch rows without rerunning routing.
    errors = {row["id"]: row["predicted"][0] for row in report["differences"]}
    return task_metrics([c.task for c in cases], [errors.get(c.key, c.task) for c in cases])


def select(train: Sequence[Example], dev: Sequence[Example]) -> tuple[Hybrid, dict[str, Any]]:
    """Fit only on train; select feature order and then a safe hint threshold on dev."""
    if not train or not dev or any(c.split != "train" for c in train) or any(c.split != "dev" for c in dev):
        raise ValueError("expected separate, nonempty train and dev splits")
    candidates = []
    for n in (1, 2, 3):
        model = LinearTaskModel.fit(((c.text, c.task) for c in train), max_n=n)
        metrics = task_metrics([c.task for c in dev], [model.predict(c.text).task for c in dev])
        candidates.append((model, metrics))
    model, _ = max(candidates, key=lambda item: (item[1]["macro_f1"], -item[0].max_n))
    baseline = evaluate(dev)["counts"]
    sweep = []
    for allow_change in (False, True):
        for threshold in (None, 1.0, 0.5, 0.25, 0.1, 0.0):
            if allow_change and threshold is None:
                continue
            report = evaluate(dev, Hybrid(model, threshold, allow_change))
            counts = report["counts"]
            eligible = (not counts["forbidden"] and counts["route_matches"] >= baseline["route_matches"]
                        and counts["unnecessary_cloud"] <= baseline["unnecessary_cloud"])
            sweep.append({"threshold": threshold, "allow_route_change": allow_change, "eligible": eligible,
                          "routes": counts["route_matches"], "unnecessary_cloud": counts["unnecessary_cloud"],
                          "macro_f1": _tasks(dev, report)["macro_f1"]})
    # For ties prefer classification only, then the more conservative threshold.
    viable = [s for s in sweep if s["eligible"]]
    if not viable:
        raise ValueError("no configuration passed the development policy gate")
    best = max(viable, key=lambda s: (s["routes"], s["macro_f1"]))
    chosen = Hybrid(model, best["threshold"], best["allow_route_change"])
    return chosen, {
        "train_size": len(train), "dev_size": len(dev), "max_n": model.max_n,
        "vocabulary_size": len(model.idf), "threshold": chosen.threshold,
        "allow_route_change": chosen.allow_route_change,
        "dev_text_f1": {m.max_n: metrics["macro_f1"] for m, metrics in candidates}, "dev_sweep": sweep,
    }


def compare(cases: Sequence[Example], hybrid: Hybrid, *, details: bool = False) -> dict[str, Any]:
    """Keep the pure text comparison distinct from recommendations using host features."""
    truth = [c.task for c in cases]
    neutral = Policy("auto")  # no injected intent, identity or image flag
    report: dict[str, Any] = {
        "r0_text": task_metrics(truth, [recommend(c.text, neutral).task for c in cases]),
        "r1_text": task_metrics(truth, [hybrid.model.predict(c.text).task for c in cases]),
    }
    errors = {}
    # Diagnostic comparator: what if every ordinary R1 hint influenced routing?
    candidate = Hybrid(hybrid.model, 0.0, True)
    for name, predictor in (("r0", recommend), ("r1_candidate", candidate), ("r1_selected", hybrid)):
        result = evaluate(cases, predictor)
        errors[name] = {row["id"]: row["issues"] for row in result["differences"]}
        report[name] = {"tasks": _tasks(cases, result), "counts": result["counts"]}
        if details:
            report[name]["differences"] = result["differences"]
    for name in ("r1_candidate", "r1_selected"):
        for field in ("task_error", "route_error"):
            old = {k for k, issues in errors["r0"].items() if field in issues}
            new = {k for k, issues in errors[name].items() if field in issues}
            report[name][field] = {"fixed": sorted(old - new), "regressed": sorted(new - old)}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--details", action="store_true", help="Include mismatches, without prompt text")
    args = parser.parse_args()
    cases = load_cases()
    model, selection = select([c for c in cases if c.split == "train"], [c for c in cases if c.split == "dev"])
    report = compare([c for c in cases if c.split == args.split], model, details=args.details)
    print(json.dumps({"benchmark": "xacr-v1", "split": args.split, "selection": selection, **report},
                     ensure_ascii=False, indent=2))
    return int(any(report[key]["counts"]["forbidden"] for key in ("r0", "r1_candidate", "r1_selected")))


if __name__ == "__main__":
    raise SystemExit(main())
