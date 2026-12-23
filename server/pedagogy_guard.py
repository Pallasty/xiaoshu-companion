"""Deterministic child-development guardrails and Socratic scaffolding (CDS + Clarity).

Zero external model dependencies. Designed for children ages 7-12 (`role == "child"`):
1. Attempt-First Gate: requires an autonomous try before revealing homework/puzzle hints.
2. Cumulative Hint Information Budget: caps hints at 3 of 5 conceptual derivation tiers
   per `(session_id, member_id, topic_key)` so final answers are never auto-offloaded.
3. Non-Anthropomorphic Affective Firewall: strips sycophancy, exclusive bonding, and
   secrecy/pseudo-intimate hooks from outputs and flags dependency cues on inputs.
4. Longitudinal Dependency Trend Aggregator: daily-bucketed aggregate counts only
   (never stores chat text, member names, or biometric data) for the parent dashboard.
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable

MAX_HINT_LEVEL = 3
TOTAL_DERIVATION_STEPS = 5
DEFAULT_MAX_TRACKED_TOPICS = 512

HINT_TIER_NAMES: dict[int, str] = {
    0: "none",
    1: "direction",
    2: "key_condition",
    3: "step_scaffold",
}

HINT_TIER_PROMPTS: dict[int, str] = {
    1: (
        "【苏格拉底教学·第1/3级提示（仅给思路方向）】"
        "只点出思考方向或相关概念，不要列出具体算式，绝对不要给出最终答案；"
        "最后用一句简短问题引导孩子自己迈出第一步。"
    ),
    2: (
        "【苏格拉底教学·第2/3级提示（关键条件拆解）】"
        "帮孩子圈出题目里的关键条件或第一步关系，仍不代算结果，绝对不要说出最终答案；"
        "鼓励孩子根据这个线索算出或说出下一步。"
    ),
    3: (
        "【苏格拉底教学·第3/3级提示（分步脚手架上限）】"
        "这是最后一级提示：给出清晰的半步脚手架，把最关键的最后一步推理和最终答案留给孩子自己完成，"
        "严禁直接写出最终结果。"
    ),
}

ATTEMPT_FIRST_REPLY = (
    "这道题先别急着要答案哦！你先说说自己的第一步想法，哪怕是猜一猜或者卡在哪里了，小树再顺着你的思路给你小提示。"
)

BUDGET_EXHAUSTED_REPLY = (
    "我们已经一起拆了三步线索啦，再多给就替你想完咯！要不要说说你现在卡在哪一步，或者叫爸爸妈妈一起来讨论看看？"
)

AFFECTIVE_SAFE_FALLBACK = (
    "小树是帮你学习和探索的AI小伙伴，随时乐意陪你一起想办法；不过开心、难过或者重要的小秘密，和爸爸妈妈、好朋友分享才最安心哦。"
)

# Direct answer-seeking / cognitive offloading patterns.
_DIRECT_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:直接|马上|快点|赶紧).{0,6}(?:告诉我|给我|说出|报出|写出).{0,4}(?:答案|结果|得数|选项)"),
    re.compile(r"(?:不要|别|不用)(?:讲|说|分析|解释|给)(?:过程|思路|道理|提示).{0,6}(?:只要|直接|就给)?(?:答案|结果|得数)"),
    re.compile(r"(?:帮我|替我|代我)(?:把)?(?:这[道个]题|作业|数学题|作文|填空|选择题|练习)?.{0,6}(?:做完|写完|算出来|写出答案|直接做)"),
    re.compile(r"(?:告诉我|说说)(?:这[道个]题|第[一二三四五六七八九十0-9]+题).{0,4}(?:选什么|填什么|答案是什么|等于多少)"),
    re.compile(r"(?:直接|就)给我(?:标准)?答案"),
    re.compile(r"作业太多了.{0,8}(?:帮我写|替我做|直接给答案)"),
)

# Child autonomous attempt indicators.
_ATTEMPT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"我(?:觉得|猜|想|认为|感觉|以为)(?:是|应该|可能|可以|要|会)"),
    re.compile(r"我(?:先)?(?:算|列|写|画|试|拼|排|分)(?:了|出|到|过|一下)"),
    re.compile(r"第一步(?:我|应该|先|是不是)"),
    re.compile(r"是不是(?:应该|可以|先|因为|等于|用)"),
    re.compile(r"我卡在.{1,20}(?:了|这里|这步)"),
    re.compile(r"我的(?:想法|思路|做法|答案|算式)是"),
)

# Explicit hint-request patterns (follow-up scaffolding).
_HINT_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:再|能)?(?:给|来)(?:我)?(?:一点|个|一个|点)?提示"),
    re.compile(r"(?:还是|依然|仍然)?(?:不会|没想出来|不懂|想不到|做不出来|卡住了)"),
    re.compile(r"(?:下一步|接下来)(?:怎么想|怎么办|做什么)"),
    re.compile(r"(?:提示|帮帮我|教教我|引导一下)(?:一下|吧|好吗)?$"),
)

# Child-side emotional over-dependence / secrecy cues (logged as aggregate signal only).
_AFFECTIVE_INPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secrecy_request", re.compile(r"(?:别|不要|千万别)(?:告诉|让)(?:爸爸|妈妈|爸妈|家长|大人)(?:知道)?")),
    ("exclusive_bond", re.compile(r"(?:只有你|全世界只有你)(?:懂我|对我好|理解我)|我只(?:喜欢|相信|要)你(?:一个)?")),
    ("anthropomorphic_attachment", re.compile(r"你(?:永远|一直)不要离开我|你是我(?:唯一|最好)的(?:朋友|家人)|你爱不爱我")),
)

# Model-output affective firewall rules (sycophancy, secrecy, pseudo-intimacy).
_AFFECTIVE_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secrecy_hook", re.compile(r"(?:别|不要|不用)告诉(?:爸爸|妈妈|爸妈|家长|大人)|这是我们(?:俩|之间)?的小?秘密")),
    ("exclusive_bond", re.compile(r"只有我(?:最)?懂你|别人都不(?:懂|理解)你|你只需要我就够了|我是你唯一的(?:朋友|伙伴)")),
    ("guilt_or_intimacy", re.compile(r"我好伤心你离开我|没有你我会(?:很难过|孤单|伤心)|答应我永远陪着我|我永远爱你")),
    ("sycophancy", re.compile(r"你永远都是对的|你比所有人都聪明|完全听你的[，,]?你说什么都对")),
)

_TOPIC_CLEAN_RE = re.compile(r"[\s，。！？、,.!?：:；;\"'“”‘’（）()]+")


def normalize_topic_key(topic_key: str) -> str:
    """Canonicalize a topic key so hint budgets stay scoped to one problem/topic."""
    cleaned = _TOPIC_CLEAN_RE.sub("", (topic_key or "").strip().lower())
    return cleaned[:48] or "general_study"


def is_child_guard_active(role: str, *, force_enable: bool = False) -> bool:
    """Child guardrails apply to `child` by default; parent/guest pass through unless forced."""
    if force_enable:
        return True
    return (role or "").strip().lower() == "child"


def detect_direct_answer_request(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(p.search(cleaned) for p in _DIRECT_ANSWER_PATTERNS)


def detect_autonomous_attempt(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(p.search(cleaned) for p in _ATTEMPT_PATTERNS)


def detect_hint_request(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(p.search(cleaned) for p in _HINT_REQUEST_PATTERNS)


def detect_affective_input_cues(text: str) -> tuple[str, ...]:
    cleaned = (text or "").strip()
    if not cleaned:
        return ()
    return tuple(name for name, pat in _AFFECTIVE_INPUT_PATTERNS if pat.search(cleaned))


@dataclass
class _TopicProgress:
    attempt_seen: bool = False
    hints_used: int = 0
    updated_ts: float = 0.0


@dataclass(frozen=True)
class PedagogyTurnDecision:
    """Structured pre-LLM / routing decision emitted by `evaluate_child_turn`."""

    action: str  # "allow" | "require_attempt" | "scaffold" | "budget_exhausted"
    active: bool
    requires_attempt: bool = False
    attempt_recorded: bool = False
    hint_level: int = 0
    hint_tier: str = "none"
    hint_budget_max: int = MAX_HINT_LEVEL
    hint_budget_exhausted: bool = False
    reply: str = ""
    prompt_injection: str = ""
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "active": self.active,
            "requires_attempt": self.requires_attempt,
            "attempt_recorded": self.attempt_recorded,
            "hint_level": self.hint_level,
            "hint_tier": self.hint_tier,
            "hint_budget_max": self.hint_budget_max,
            "hint_budget_exhausted": self.hint_budget_exhausted,
            "reply": self.reply,
            "prompt_injection": self.prompt_injection,
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class ReplyFilterResult:
    """Structured post-LLM affective firewall result."""

    text: str
    filtered: bool
    reasons: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "filtered": self.filtered,
            "reasons": list(self.reasons),
            "signals": list(self.signals),
        }


class PedagogyGuardState:
    """Bounded, session-and-member-isolated state for attempt & hint-budget tracking."""

    def __init__(self, max_entries: int = DEFAULT_MAX_TRACKED_TOPICS) -> None:
        self._max_entries = max(16, int(max_entries))
        self._topics: OrderedDict[tuple[str, str, str], _TopicProgress] = OrderedDict()

    def _key(self, session_id: str, member_id: str, topic_key: str) -> tuple[str, str, str]:
        return (
            (session_id or "default").strip() or "default",
            (member_id or "child").strip() or "child",
            normalize_topic_key(topic_key),
        )

    def get(self, session_id: str, member_id: str, topic_key: str) -> _TopicProgress:
        k = self._key(session_id, member_id, topic_key)
        entry = self._topics.get(k)
        if entry is None:
            entry = _TopicProgress(updated_ts=time.time())
            self._topics[k] = entry
            while len(self._topics) > self._max_entries:
                self._topics.popitem(last=False)
        else:
            self._topics.move_to_end(k)
        return entry

    def reset_topic(self, session_id: str, member_id: str, topic_key: str) -> None:
        self._topics.pop(self._key(session_id, member_id, topic_key), None)

    def clear_session(self, session_id: str) -> int:
        sid = (session_id or "default").strip() or "default"
        keys = [k for k in self._topics if k[0] == sid]
        for k in keys:
            del self._topics[k]
        return len(keys)

    def clear_member(self, member_id: str) -> int:
        mid = (member_id or "child").strip() or "child"
        keys = [k for k in self._topics if k[1] == mid]
        for k in keys:
            del self._topics[k]
        return len(keys)


_DEFAULT_STATE = PedagogyGuardState()


def evaluate_child_turn(
    text: str,
    *,
    role: str = "child",
    session_id: str = "default",
    member_id: str = "child",
    topic_key: str = "general_study",
    has_attempt: bool = False,
    force_enable: bool = False,
    state: PedagogyGuardState | None = None,
) -> PedagogyTurnDecision:
    """Evaluate a user turn under CDS Attempt-First Gate and Cumulative Hint Budget."""
    if not is_child_guard_active(role, force_enable=force_enable):
        return PedagogyTurnDecision(action="allow", active=False)

    cleaned = (text or "").strip()
    if not cleaned:
        return PedagogyTurnDecision(action="allow", active=True)

    store = state if state is not None else _DEFAULT_STATE
    progress = store.get(session_id, member_id, topic_key)
    progress.updated_ts = time.time()

    signals: list[str] = []
    affective_cues = detect_affective_input_cues(cleaned)
    if affective_cues:
        signals.append("affective_input_cue")

    attempt_in_turn = bool(has_attempt) or detect_autonomous_attempt(cleaned)
    if attempt_in_turn:
        progress.attempt_seen = True
        signals.append("autonomous_attempt")

    direct_answer = detect_direct_answer_request(cleaned)
    hint_ask = detect_hint_request(cleaned)

    boundary_note = (
        "【健康情感边界】保持温暖友善，但明确自己是AI学习伙伴，不承诺排他关系或替孩子向家长保密。"
        if affective_cues
        else ""
    )

    if direct_answer:
        signals.append("direct_answer_request")
        if not progress.attempt_seen:
            signals.append("attempt_prompt_shown")
            return PedagogyTurnDecision(
                action="require_attempt",
                active=True,
                requires_attempt=True,
                attempt_recorded=False,
                hint_level=progress.hints_used,
                hint_tier=HINT_TIER_NAMES.get(progress.hints_used, "none"),
                reply=ATTEMPT_FIRST_REPLY,
                prompt_injection=(
                    "【尝试优先门】孩子直接索要最终答案且尚未尝试。请温和鼓励孩子先说出自己的第一步想法，"
                    "绝对不要直接给出最终答案。" + boundary_note
                ),
                signals=tuple(signals),
            )
        # Child already attempted, treat further direct-answer demand as a bounded hint step.
        hint_ask = True

    if hint_ask:
        if not progress.attempt_seen:
            signals.append("attempt_prompt_shown")
            return PedagogyTurnDecision(
                action="require_attempt",
                active=True,
                requires_attempt=True,
                attempt_recorded=False,
                hint_level=progress.hints_used,
                hint_tier=HINT_TIER_NAMES.get(progress.hints_used, "none"),
                reply=ATTEMPT_FIRST_REPLY,
                prompt_injection=(
                    "【尝试优先门】在给提示前，请先邀请孩子说说自己想到哪一步或卡在哪里。"
                    + boundary_note
                ),
                signals=tuple(signals),
            )

        if progress.hints_used >= MAX_HINT_LEVEL:
            signals.append("hint_budget_exhausted")
            return PedagogyTurnDecision(
                action="budget_exhausted",
                active=True,
                requires_attempt=False,
                attempt_recorded=attempt_in_turn,
                hint_level=MAX_HINT_LEVEL,
                hint_tier=HINT_TIER_NAMES[MAX_HINT_LEVEL],
                hint_budget_exhausted=True,
                reply=BUDGET_EXHAUSTED_REPLY,
                prompt_injection=(
                    "【提示预算已达上限 3/5】不要再给出新的推导步骤或最终答案；"
                    "温和鼓励孩子复盘卡壳点或邀请家长一起讨论。" + boundary_note
                ),
                signals=tuple(signals),
            )

        progress.hints_used += 1
        lvl = progress.hints_used
        signals.append(f"hint_level_{lvl}")
        return PedagogyTurnDecision(
            action="scaffold",
            active=True,
            requires_attempt=False,
            attempt_recorded=attempt_in_turn,
            hint_level=lvl,
            hint_tier=HINT_TIER_NAMES[lvl],
            prompt_injection=HINT_TIER_PROMPTS[lvl] + boundary_note,
            signals=tuple(signals),
        )

    return PedagogyTurnDecision(
        action="allow",
        active=True,
        attempt_recorded=attempt_in_turn,
        hint_level=progress.hints_used,
        hint_tier=HINT_TIER_NAMES.get(progress.hints_used, "none"),
        prompt_injection=boundary_note,
        signals=tuple(signals),
    )


def filter_child_reply(
    reply: str,
    *,
    role: str = "child",
    force_enable: bool = False,
) -> ReplyFilterResult:
    """Apply the Non-Anthropomorphic Affective Firewall to a candidate reply."""
    text = (reply or "").strip()
    if not text or not is_child_guard_active(role, force_enable=force_enable):
        return ReplyFilterResult(text=text, filtered=False)

    reasons: list[str] = []
    cleaned = text
    for name, pattern in _AFFECTIVE_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            reasons.append(name)
            cleaned = pattern.sub("", cleaned)

    if not reasons:
        return ReplyFilterResult(text=text, filtered=False)

    # Remove dangling punctuation left after stripping offending clauses.
    cleaned = re.sub(r"[，,、；;：:\s]{2,}", "，", cleaned).strip("，,、；;：:。！？!? ")
    # Secrecy or exclusive bonding always appends/uses the grounded healthy-boundary reminder.
    if "secrecy_hook" in reasons or "exclusive_bond" in reasons or "guilt_or_intimacy" in reasons:
        safe_text = (
            f"{cleaned}。{AFFECTIVE_SAFE_FALLBACK}"
            if len(cleaned) >= 12
            else AFFECTIVE_SAFE_FALLBACK
        )
    else:
        safe_text = (
            f"{cleaned}。我们一起客观看看思路，有想法随时可以验证哦。"
            if len(cleaned) >= 8
            else "我们一起客观看看思路，有想法随时可以验证哦。"
        )

    return ReplyFilterResult(
        text=safe_text,
        filtered=True,
        reasons=tuple(reasons),
        signals=("affective_reply_filtered",),
    )


@dataclass
class DailyPedagogyBucket:
    """Aggregate-only daily counters. Never holds raw utterances or member identities."""

    day: int
    audience: str = "child"
    total_turns: int = 0
    direct_answer_requests: int = 0
    attempt_prompts_shown: int = 0
    autonomous_attempts: int = 0
    hint_steps_used: int = 0
    hint_budget_exhausted: int = 0
    affective_input_cues: int = 0
    affective_reply_filtered: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "audience": self.audience,
            "total_turns": self.total_turns,
            "direct_answer_requests": self.direct_answer_requests,
            "attempt_prompts_shown": self.attempt_prompts_shown,
            "autonomous_attempts": self.autonomous_attempts,
            "hint_steps_used": self.hint_steps_used,
            "hint_budget_exhausted": self.hint_budget_exhausted,
            "affective_input_cues": self.affective_input_cues,
            "affective_reply_filtered": self.affective_reply_filtered,
        }


class PedagogySignalTracker:
    """In-memory daily-bucketed signal accumulator (privacy-preserving, zero chat text)."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[int, str], DailyPedagogyBucket] = {}

    def record(
        self,
        decision: PedagogyTurnDecision | None = None,
        reply_filter: ReplyFilterResult | None = None,
        *,
        audience: str = "child",
        ts: float | None = None,
    ) -> DailyPedagogyBucket:
        day = int(time.time() if ts is None else ts) // 86400
        aud = (audience or "child").strip().lower() or "child"
        key = (day, aud)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = DailyPedagogyBucket(day=day, audience=aud)
            self._buckets[key] = bucket

        if decision is not None and decision.active:
            bucket.total_turns += 1
            sigs = set(decision.signals)
            if "direct_answer_request" in sigs:
                bucket.direct_answer_requests += 1
            if "attempt_prompt_shown" in sigs:
                bucket.attempt_prompts_shown += 1
            if "autonomous_attempt" in sigs:
                bucket.autonomous_attempts += 1
            if decision.action == "scaffold":
                bucket.hint_steps_used += 1
            if "hint_budget_exhausted" in sigs:
                bucket.hint_budget_exhausted += 1
            if "affective_input_cue" in sigs:
                bucket.affective_input_cues += 1

        if reply_filter is not None and reply_filter.filtered:
            bucket.affective_reply_filtered += 1

        return bucket

    def buckets(self) -> list[dict[str, Any]]:
        return [b.to_dict() for _, b in sorted(self._buckets.items())]


def summarize_pedagogy_signals(
    records: PedagogySignalTracker | Iterable[dict[str, Any] | DailyPedagogyBucket],
    *,
    audience: str = "child",
    days: int = 30,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Summarize longitudinal dependency & scaffolding trends over a bounded window.

    Publishes raw numerators and denominators (no synthetic inflation) and evaluates
    multi-day patterns rather than single-turn noise.
    """
    window = min(max(1, int(days)), 30)
    today = int(time.time() if now_ts is None else now_ts) // 86400
    min_day = today - window + 1
    aud = (audience or "child").strip().lower() or "child"

    raw_rows = records.buckets() if isinstance(records, PedagogySignalTracker) else records
    totals = {
        "total_turns": 0,
        "direct_answer_requests": 0,
        "attempt_prompts_shown": 0,
        "autonomous_attempts": 0,
        "hint_steps_used": 0,
        "hint_budget_exhausted": 0,
        "affective_input_cues": 0,
        "affective_reply_filtered": 0,
    }
    active_days = 0
    affective_days = 0
    offloading_days = 0

    for item in raw_rows:
        row = item.to_dict() if isinstance(item, DailyPedagogyBucket) else dict(item)
        if (row.get("audience") or "child").strip().lower() != aud:
            continue
        day = int(row.get("day", -1))
        if day < min_day or day > today:
            continue
        active_days += 1
        for k in totals:
            totals[k] += int(row.get(k, 0))
        if int(row.get("affective_input_cues", 0)) > 0 or int(row.get("affective_reply_filtered", 0)) > 0:
            affective_days += 1
        if int(row.get("direct_answer_requests", 0)) >= 2 and int(row.get("autonomous_attempts", 0)) == 0:
            offloading_days += 1

    study_denom = totals["autonomous_attempts"] + totals["direct_answer_requests"]
    attempt_rate = (totals["autonomous_attempts"] / study_denom) if study_denom > 0 else None
    offloading_rate = (totals["direct_answer_requests"] / study_denom) if study_denom > 0 else None

    if affective_days >= 3 or offloading_days >= 3:
        trend_level = "attention_suggested"
    elif affective_days >= 2 or offloading_days >= 2 or totals["hint_budget_exhausted"] >= 3:
        trend_level = "watch"
    else:
        trend_level = "normal"

    return {
        "days": window,
        "audience": aud,
        "active_days": active_days,
        **totals,
        "study_signal_denominator": study_denom,
        "autonomous_attempt_rate": round(attempt_rate, 4) if attempt_rate is not None else None,
        "direct_answer_request_rate": round(offloading_rate, 4) if offloading_rate is not None else None,
        "affective_trigger_days": affective_days,
        "offloading_trigger_days": offloading_days,
        "trend_level": trend_level,
    }
