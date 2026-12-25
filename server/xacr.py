"""XACR v1: deterministic, advisory-only routing. No I/O, model or executor imports."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Capability:
    """Adapter support, not a claim about service health, credentials or price."""

    remote: bool
    desktop: bool = False
    vision: bool = False
    tools: bool = False
    efforts: tuple[str, ...] = ()


CAPABILITIES = {
    "fast_2b": Capability(False, efforts=("off",)),
    "local_qwen4": Capability(False, vision=True, tools=True, efforts=("off", "on")),
    "codex_exec": Capability(True, desktop=True, vision=True, tools=True, efforts=("low", "medium", "high")),
    "freehand_cli": Capability(True, desktop=True, efforts=("none", "low", "medium", "high", "xhigh", "max")),
    "cursor_cli": Capability(True, desktop=True),
    "kilo_autofree": Capability(True, vision=True, tools=True),
    "grok_http": Capability(True, vision=True, tools=True),
}


@dataclass(frozen=True)
class Policy:
    """Sanitized host snapshot before charging this turn. No member identifiers."""

    backend: str
    hybrid: bool = False
    budget_available: bool = False
    desktop_allowed: bool = False
    guest: bool = True
    private: bool = False
    vision_consent: bool = False
    lookup_allowed: bool = False
    fast_enabled: bool = False
    unavailable: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ShadowDecision:
    """Closed categories only. Never include prompt, identity, handoff or tool arguments."""

    task: str
    difficulty: str
    depth: str
    tools: bool
    vision: bool
    backend: str
    tier: str
    effort: str
    reason: str
    version: str = "xacr-rules-v1"

    def compare(self, backend: str, tier: str, requested_effort: str, *, fallback: bool) -> dict[str, Any]:
        """Compare with a real plan, not with its unobserved counterfactual quality."""
        cap = CAPABILITIES.get(backend)
        request = requested_effort if cap and requested_effort in cap.efforts else "unknown"
        if not self.backend or fallback:
            result = "abstain" if not self.backend else "fallback"
        elif self.backend != backend or self.tier != tier:
            result = "route_diff"
        elif request == "unknown" or self.effort == "unknown":
            result = "same_route"
        else:
            result = "match" if self.effort == request else "effort_diff"
        return {**asdict(self), "requested_effort": request, "comparison": result}


def _blocked(backend: str, policy: Policy, *, tools: bool, vision: bool) -> str:
    cap = CAPABILITIES.get(backend)
    if not cap or backend in policy.unavailable or (backend == "fast_2b" and not policy.fast_enabled):
        return "unavailable"
    if cap.remote:
        if policy.private or policy.guest:
            return "local_only"
        if not policy.hybrid:
            return "offline"
        if not policy.budget_available:
            return "budget"
        if cap.desktop and not policy.desktop_allowed:
            return "desktop_denied"
        if vision and not policy.vision_consent:
            return "vision_local"
    if vision and not cap.vision:
        return "no_vision"
    if tools and (not cap.tools or not policy.lookup_allowed):
        return "tools_denied"
    return ""


def recommend(
    text: str, policy: Policy, *, depth: str = "balanced", vision: bool = False,
    intent: str | None = None, force_deep: bool = False, task_hint: str = "",
) -> ShadowDecision:
    """Return a rule baseline; manual locks can abstain but never change backend."""
    depth = depth if depth in ("fast", "balanced", "deep") else "balanced"
    lower = text[:4096].lower()
    tools = bool(intent or re.search(r"搜索|查一下|联网|实时|搜一下", lower))
    if policy.private or intent in ("memory", "home", "story"):
        task = "personal"
    elif vision:
        task = "vision"
    elif tools:
        task = "lookup"
    elif task_hint in ("chat", "knowledge", "creative", "reasoning", "coding"):
        # Offline R1 can suggest ordinary semantics only, never privileges or tool use.
        task = task_hint
    elif re.search(r"代码|编程|调试|脚本|python|rust|debug|bug|typescript|sql", lower):
        task = "coding"
    elif re.search(r"推导|证明|数学|方程|计算|几何|逻辑", lower):
        task = "reasoning"
    elif re.search(r"故事|创作|写诗|作文", lower):
        task = "creative"
    elif re.search(r"解释|为什么|原理|区别|比较|分析", lower):
        task = "knowledge"
    else:
        task = "chat"
    hard = force_deep or depth == "deep" or bool(re.search(r"多步骤|逐步推导|详细证明|架构设计|并发调试", lower))
    difficulty = "hard" if hard else "simple" if task == "chat" and len(lower) <= 24 else "standard"

    def result(backend: str, tier: str, reason: str) -> ShadowDecision:
        effort = "unknown"
        if backend == "fast_2b":
            effort = "off"
        elif backend == "local_qwen4":
            effort = "on" if hard else "off"
        elif backend in ("codex_exec", "freehand_cli"):
            effort = "high" if hard else "low" if difficulty == "simple" or depth == "fast" else "medium"
        return ShadowDecision(task, difficulty, depth, tools, vision, backend, tier, effort, reason)

    def blocked(backend: str) -> str:
        if task == "personal" and backend != "local_qwen4":
            return "local_only"
        return _blocked(backend, policy, tools=tools, vision=vision)

    # Offline is a fast-path-only host contract, not permission to start a deep model.
    if not policy.hybrid:
        if policy.backend in ("auto", "fast_2b") and not blocked("fast_2b"):
            return result("fast_2b", "fast_2b", "offline")
        return result("", "", "offline")
    if policy.backend != "auto":
        reason = blocked(policy.backend)
        if reason:
            return result("", "", reason)
        return result(policy.backend, "manual", "manual_lock")

    # Same pool as host Auto: never add a manually configured provider implicitly.
    if difficulty == "simple" and not blocked("fast_2b"):
        return result("fast_2b", "fast_2b", "short_chat")
    reason = "local_default"
    if not intent and (hard or (task in ("coding", "reasoning") and depth != "fast")):
        reason = blocked("codex_exec")
        if not reason:
            return result("codex_exec", "cloud_flagship" if hard else "cloud_fast", "task_budget")
    local_block = blocked("local_qwen4")
    if local_block:
        return result("", "", local_block)
    return result("local_qwen4", "local_qwen4", reason)
