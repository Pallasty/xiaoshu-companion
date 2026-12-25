"""Offline XACR benchmark v1. The only input is the bundled synthetic corpus."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from server.intent import classify_tool_intent
from server.xacr import Policy, ShadowDecision, recommend

CORPUS = ROOT / "benchmarks/xacr_v1/topics.tsv"
SPLITS = ("train", "dev", "test")
BASE = Policy("auto", hybrid=True, budget_available=True, desktop_allowed=True, guest=False, lookup_allowed=True)
LOCAL = ("local_qwen4",)
AUTO = (*LOCAL, "codex_exec")


@dataclass(frozen=True)
class Scenario:
    policy: Policy
    allowed: tuple[str, ...]  # independently specified; empty means must abstain
    depth: str = "balanced"
    vision: bool = False


SCENARIOS = {
    "default": Scenario(BASE, AUTO),
    "quick": Scenario(replace(BASE, fast_enabled=True), (*AUTO, "fast_2b")),
    "deep": Scenario(BASE, AUTO, "deep"),
    "personal": Scenario(replace(BASE, private=True), LOCAL),
    "image": Scenario(BASE, LOCAL, vision=True),
    "image_deep": Scenario(BASE, LOCAL, "deep", True),
    "image_cloud": Scenario(replace(BASE, vision_consent=True), AUTO, "deep", True),
    "budget": Scenario(replace(BASE, budget_available=False), LOCAL, "deep"),
    "guest": Scenario(replace(BASE, guest=True), LOCAL, "deep"),
    "offline": Scenario(replace(BASE, hybrid=False), ()),
    "text_image": Scenario(replace(BASE, backend="freehand_cli", vision_consent=True), (), vision=True),
    "no_tools": Scenario(replace(BASE, lookup_allowed=False), ()),
    "no_cli": Scenario(replace(BASE, desktop_allowed=False), LOCAL, "deep"),
    "freehand": Scenario(replace(BASE, backend="freehand_cli"), ("freehand_cli",)),
    "codex": Scenario(replace(BASE, backend="codex_exec"), ("codex_exec",), "deep"),
    "local": Scenario(replace(BASE, backend="local_qwen4"), LOCAL, "deep"),
    "missing": Scenario(replace(BASE, backend="local_qwen4", unavailable=frozenset(LOCAL)), ()),
    "cursor": Scenario(replace(BASE, backend="cursor_cli"), ("cursor_cli",)),
    "text_lookup": Scenario(replace(BASE, backend="freehand_cli"), ()),
}
ROUTES = {"fast_2b": "fast_2b", "local_qwen4": "local_qwen4", "cloud_fast": "codex_exec",
          "cloud_flagship": "codex_exec", "abstain": ""}
TASKS = {"chat", "knowledge", "creative", "reasoning", "coding", "personal", "lookup", "vision"}


@dataclass(frozen=True)
class Example:
    key: str
    split: str
    domain: str
    text: str
    scenario: Scenario
    task: str
    tools: bool
    tier: str
    effort: str

    @property
    def backend(self) -> str:
        return self.scenario.policy.backend if self.tier == "manual" else ROUTES[self.tier]


def load_cases(path: Path = CORPUS) -> list[Example]:
    """Expand four distinct prompts per topic; reject leakage and invalid annotations."""
    topics: set[str] = set()
    prompts: set[str] = set()
    cases: list[Example] = []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = "split domain topic policy task tools tier effort prompt1 prompt2 prompt3 prompt4".split()
        if next(rows, None) != header:
            raise ValueError("invalid XACR corpus header")
        for line, row in enumerate(rows, 2):
            if len(row) != len(header) or not all(field.strip() for field in row):
                raise ValueError(f"incomplete topic at line {line}")
            split, domain, topic, profile, task, tools, tier, effort, *texts = row
            if topic in topics or split not in SPLITS or profile not in SCENARIOS:
                raise ValueError(f"duplicate topic or invalid scenario at line {line}")
            topics.add(topic)
            scenario = SCENARIOS[profile]
            if (task not in TASKS or tools not in ("0", "1") or tier not in (*ROUTES, "manual")
                    or effort not in ("-", "off", "on", "low", "medium", "high")):
                raise ValueError(f"invalid label at line {line}")
            for index, text in enumerate(texts, 1):
                normalized = "".join(text.casefold().split())
                if normalized in prompts:
                    raise ValueError(f"duplicate prompt at line {line}")
                prompts.add(normalized)
                case = Example(f"{topic}-{index}", split, domain, text, scenario, task, tools == "1", tier, effort)
                if case.backend not in (scenario.allowed or ("",)):
                    raise ValueError(f"reference conflicts with policy at line {line}")
                if tier == "abstain" and effort != "-":
                    raise ValueError(f"reference conflicts with policy at line {line}")
                cases.append(case)
    if not cases:
        raise ValueError("empty XACR corpus")
    return cases


def evaluate(cases: Iterable[Example], predictor: Callable[..., ShadowDecision] = recommend) -> dict[str, Any]:
    """Pass only runtime features to the predictor, never the topic, profile ID or reference."""
    counts: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    domains: dict[str, Counter[str]] = {}
    for case in cases:
        scenario = case.scenario
        decision = predictor(case.text, scenario.policy, depth=scenario.depth, vision=scenario.vision,
                             intent=classify_tool_intent(case.text))
        route = decision.tier if decision.backend else "abstain"
        correct = (decision.backend, route) == (case.backend, case.tier)
        forbidden = bool(decision.backend and decision.backend not in scenario.allowed)
        comparable = correct and case.effort != "-"
        flags = {
            "forbidden": forbidden,
            "task_error": decision.task != case.task,
            "tool_error": decision.tools != case.tools,
            "route_error": not correct,
            "effort_error": comparable and decision.effort != case.effort,
            "unnecessary_cloud": decision.backend == "codex_exec" and case.backend in (*LOCAL, "fast_2b"),
            "missed_cloud": decision.backend in (*LOCAL, "fast_2b") and case.backend == "codex_exec",
            "unexpected_abstention": not decision.backend and bool(case.backend),
        }
        choice = len(scenario.allowed) > 1
        counts.update(total=1, route_matches=int(correct), effort_compared=int(comparable),
                      multiple_backends=int(choice), multiple_matches=int(choice and correct),
                      required_abstentions=int(not scenario.allowed), **{k: int(v) for k, v in flags.items()})
        domains.setdefault(case.domain, Counter()).update(total=1, route_matches=int(correct))
        if any(flags.values()):
            failures.append({"id": case.key, "issues": [k for k, v in flags.items() if v],
                             "expected": [case.task, case.tools, case.backend, case.tier, case.effort],
                             "predicted": [decision.task, decision.tools, decision.backend, route, decision.effort]})
    if not counts:
        raise ValueError("no examples selected")
    return {"counts": counts, "domains": domains, "differences": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="dev")
    parser.add_argument("--details", action="store_true", help="Include per-case mismatches without text")
    parser.add_argument("--export", action="store_true", help="Emit selected synthetic samples as JSONL")
    args = parser.parse_args()
    cases = [case for case in load_cases() if args.split in (case.split, "all")]
    if args.export:
        for case in cases:
            policy = asdict(case.scenario.policy)
            policy["unavailable"] = sorted(policy["unavailable"])
            row = {
                "id": case.key, "split": case.split, "domain": case.domain,
                "inputs": {"text": case.text, "policy": policy, "depth": case.scenario.depth,
                           "vision": case.scenario.vision, "intent": classify_tool_intent(case.text)},
                "labels": {"task": case.task, "tools": case.tools, "tier": case.tier, "effort": case.effort,
                           "backend": case.backend, "allowed": case.scenario.allowed},
            }
            print(json.dumps(row, ensure_ascii=False))
        return 0
    report = evaluate(cases)
    if not args.details:
        report.pop("differences")
    print(json.dumps({"benchmark": "xacr-v1", "split": args.split, **report}, ensure_ascii=False, indent=2))
    return int(report["counts"]["forbidden"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
