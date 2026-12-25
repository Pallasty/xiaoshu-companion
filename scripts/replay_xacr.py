"""Compare synthetic host decisions with XACR. No live app, database or inference."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.intent import classify_tool_intent
from server.router import RouteDecision, resolve_dispatch_target
from server.xacr import Policy, recommend


@dataclass(frozen=True)
class Case:
    key: str
    text: str
    policy: Policy
    depth: str = "balanced"
    vision: bool = False
    proposed: str = "local_qwen4"


AUTO = Policy("auto", hybrid=True, budget_available=True, desktop_allowed=True, guest=False, lookup_allowed=True)
CASES = (
    Case("chat", "你好呀", AUTO),
    Case("quick", "你好呀", replace(AUTO, fast_enabled=True)),
    Case("coding", "用 Python 写一个排序函数", AUTO),
    Case("reasoning", "请逐步推导这个方程", AUTO),
    Case("budget", "详细证明", replace(AUTO, budget_available=False), proposed="cloud_flagship"),
    Case("offline", "讲解代码", replace(AUTO, hybrid=False)),
    Case("guest", "讲解代码", replace(AUTO, guest=True)),
    Case("private", "按我的偏好写代码", replace(AUTO, backend="local_qwen4", private=True)),
    Case("vision_local", "看图推理", AUTO, depth="deep", vision=True),
    Case("lookup", "明天天气如何", AUTO),
    Case("lookup_denied", "明天天气如何", replace(AUTO, lookup_allowed=False)),
    Case("manual", "讲故事", replace(AUTO, backend="freehand_cli"), depth="deep"),
    Case("unsupported", "看看画面", replace(AUTO, backend="freehand_cli", vision_consent=True), vision=True),
    Case("no_cli", "分析代码", replace(AUTO, desktop_allowed=False)),
)


def replay(case: Case) -> dict[str, Any]:
    """Use a fixed synthetic proposal, not a replay of an actual conversation."""
    policy = case.policy
    intent = classify_tool_intent(case.text)
    proposal = RouteDecision("cloud", "thinking", "", None, "", 0,
                             "intent_rule" if intent else "direct_qwen4", target_tier=case.proposed)
    plan = resolve_dispatch_target(
        proposal, configured_backend=policy.backend, flagship_codex_model="synthetic-flagship",
        fast_codex_model="synthetic-fast", cloud_mode="hybrid" if policy.hybrid else "offline",
        cloud_budget_exhausted=not policy.budget_available,
    )
    shadow = recommend(case.text, policy, depth=case.depth, vision=case.vision, intent=intent)
    tier = "manual" if policy.backend != "auto" else (plan.proposed_tier if plan.backend == "codex_exec" else plan.backend)
    return {"case": case.key, "host_plan": plan.backend, **shadow.compare(plan.backend, tier, "", fallback=False)}


if __name__ == "__main__":
    rows = [replay(case) for case in CASES]
    print(json.dumps({"synthetic": True, "counts": Counter(row["comparison"] for row in rows), "rows": rows},
                     ensure_ascii=False, indent=2))
