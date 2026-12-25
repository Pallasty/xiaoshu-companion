"""Wave 4B: StreamDLM-style Silence-First Proactive Governor.

Core principle ("stay invisible when silence is better"):
- Whenever nobody actively addressed Xiaoshu, the default decision is ALWAYS
  `stay_silent`.
- A proactive suggestion may surface ONLY after passing every deterministic gate:
  1. Quiet-hours fence (default 21:30–07:30, bypassed only by `emergency_alert`).
  2. Active speech / recording protection (`user_speaking=True` -> always silent).
  3. Recent user rejection / barge-in backoff (cooldown after interrupt or dismiss).
  4. Focus protection (homework/game/story scenes NEVER auto-speak proactively; at
     most emit `silent_card_only` for genuine high-utility help).
  5. Per-category cooldown and strict daily proactive budget (cards & spoken).
  6. StreamDLM net-utility gate: `utility_score >= min_utility` and
     `utility_score - interruption_cost >= min_net_margin`.
- Coordinates with `server.duflex_policy` (`OutputMode`) and NEVER relaxes
  child guardrails or personal-memory locks.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .duflex_policy import (
    SILENT_CARD_ONLY,
    SPEAK_AND_CARD,
    STAY_SILENT,
    OutputMode,
    choose_output_mode,
)

VALID_PROACTIVE_CATEGORIES: frozenset[str] = frozenset(
    {
        "emergency_alert",
        "parent_reminder",
        "timer_reminder",
        "learning_nudge",
        "rest_eye_break",
        "idle_chatter",
    }
)

# Categories that are NEVER allowed to interrupt proactively (anti-nagging).
ALWAYS_SILENT_CATEGORIES: frozenset[str] = frozenset({"idle_chatter"})


@dataclass(frozen=True)
class SilencePolicyConfig:
    """Deterministic silence-first thresholds."""

    quiet_start_minute: int = 21 * 60 + 30  # 21:30 local
    quiet_end_minute: int = 7 * 60 + 30  # 07:30 local
    backoff_after_dismiss_s: float = 20 * 60.0  # 20 min silence after user dismiss/interrupt
    category_cooldown_s: float = 30 * 60.0  # 30 min between same-category nudges
    max_daily_proactive_cards: int = 4
    max_daily_proactive_speech: int = 2
    min_utility_score: float = 0.65
    min_net_margin: float = 0.20

    def __post_init__(self) -> None:
        if not (0 <= self.quiet_start_minute < 1440 and 0 <= self.quiet_end_minute < 1440):
            raise ValueError("quiet hours minutes must be in [0, 1439]")
        if self.max_daily_proactive_cards < 0 or self.max_daily_proactive_speech < 0:
            raise ValueError("daily budgets must be >= 0")


@dataclass(frozen=True)
class ProactiveCandidate:
    """One proposed unprompted utterance/card awaiting silence-first evaluation."""

    category: str
    scene: str = "public_chat"
    role: str = "child"
    utility_score: float = 0.0
    interruption_cost: float = 0.5
    want_speech: bool = False
    user_speaking: bool = False
    game_context: bool = False
    homework: bool = False
    parent_authorized: bool = False
    local_minute_of_day: int | None = None  # optional override for deterministic tests


@dataclass(frozen=True)
class SilenceDecision:
    """Deterministic StreamDLM silence-first verdict."""

    allowed: bool
    output_mode: OutputMode
    speak: bool
    reason: str
    net_utility: float
    remaining_card_budget: int
    remaining_speech_budget: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "output_mode": self.output_mode,
            "speak": self.speak,
            "reason": self.reason,
            "net_utility": round(float(self.net_utility), 4),
            "remaining_card_budget": self.remaining_card_budget,
            "remaining_speech_budget": self.remaining_speech_budget,
        }


def is_in_quiet_hours(minute_of_day: int, config: SilencePolicyConfig) -> bool:
    """Check whether `minute_of_day` (0..1439) falls in `[quiet_start, quiet_end)`."""
    m = int(minute_of_day) % 1440
    start = config.quiet_start_minute
    end = config.quiet_end_minute
    if start == end:
        return False
    if start < end:
        return start <= m < end
    # Wraps across midnight (e.g., 21:30 -> 07:30)
    return m >= start or m < end


def _local_minute_from_ts(ts: float) -> int:
    dt = datetime.fromtimestamp(ts)
    return dt.hour * 60 + dt.minute


def _day_key_from_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


class ProactiveSilenceGovernor:
    """Stateful, silence-first proactive gate enforcing backoff, cooldowns, and daily budgets."""

    def __init__(
        self,
        config: SilencePolicyConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SilencePolicyConfig()
        self._clock = clock or time.time
        self._backoff_until: float = 0.0
        self._last_category_ts: dict[str, float] = {}
        self._budget_day: str = _day_key_from_ts(self._clock())
        self._daily_cards: int = 0
        self._daily_speech: int = 0
        self._recent_decisions: deque[dict[str, Any]] = deque(maxlen=40)

    def _roll_day_if_needed(self, now: float) -> None:
        day = _day_key_from_ts(now)
        if day != self._budget_day:
            self._budget_day = day
            self._daily_cards = 0
            self._daily_speech = 0

    def record_user_interrupt(self, *, reason: str = "barge_in") -> None:
        """Start silence backoff after the user interrupts or stops Xiaoshu."""
        now = float(self._clock())
        self._backoff_until = max(self._backoff_until, now + self.config.backoff_after_dismiss_s)
        self._recent_decisions.append({"ts": int(now), "event": "user_interrupt", "reason": reason})

    def record_user_dismiss(self, *, reason: str = "dismissed") -> None:
        """Start silence backoff after the user dismisses or ignores a proactive card."""
        now = float(self._clock())
        self._backoff_until = max(self._backoff_until, now + self.config.backoff_after_dismiss_s)
        self._recent_decisions.append({"ts": int(now), "event": "user_dismiss", "reason": reason})

    def record_proactive_emitted(self, category: str, *, spoke: bool) -> None:
        """Account for an emitted non-emergency proactive card or spoken prompt."""
        now = float(self._clock())
        self._roll_day_if_needed(now)
        clean_cat = (category or "").strip().lower()
        if clean_cat != "emergency_alert":
            self._last_category_ts[clean_cat] = now
            self._daily_cards += 1
            if spoke:
                self._daily_speech += 1

    def evaluate(
        self,
        candidate: ProactiveCandidate,
        *,
        commit_on_allow: bool = False,
    ) -> SilenceDecision:
        """Evaluate whether a proactive trigger may break silence. Default: `stay_silent`."""
        now = float(self._clock())
        self._roll_day_if_needed(now)

        rem_cards = max(0, self.config.max_daily_proactive_cards - self._daily_cards)
        rem_speech = max(0, self.config.max_daily_proactive_speech - self._daily_speech)
        clean_cat = (candidate.category or "").strip().lower()

        utility = float(candidate.utility_score) if math.isfinite(candidate.utility_score) else 0.0
        cost = float(candidate.interruption_cost) if math.isfinite(candidate.interruption_cost) else 1.0
        utility = min(max(utility, 0.0), 1.0)
        cost = min(max(cost, 0.0), 1.0)
        net_utility = utility - cost

        def _deny(reason: str) -> SilenceDecision:
            dec = SilenceDecision(
                allowed=False,
                output_mode=STAY_SILENT,
                speak=False,
                reason=reason,
                net_utility=net_utility,
                remaining_card_budget=rem_cards,
                remaining_speech_budget=rem_speech,
            )
            self._recent_decisions.append(
                {"ts": int(now), "category": clean_cat, "mode": STAY_SILENT, "reason": reason}
            )
            return dec

        # 0. Emergency alerts explicitly authorized by parent bypass quiet/budget gates
        if clean_cat == "emergency_alert":
            if not candidate.parent_authorized:
                return _deny("emergency_requires_parent_authorization")
            dec = SilenceDecision(
                allowed=True,
                output_mode=SPEAK_AND_CARD,
                speak=True,
                reason="parent_authorized_emergency",
                net_utility=net_utility,
                remaining_card_budget=rem_cards,
                remaining_speech_budget=rem_speech,
            )
            self._recent_decisions.append(
                {"ts": int(now), "category": clean_cat, "mode": SPEAK_AND_CARD, "reason": dec.reason}
            )
            return dec

        # 1. Unknown or banned nagging categories -> fail closed silent
        if clean_cat not in VALID_PROACTIVE_CATEGORIES or clean_cat in ALWAYS_SILENT_CATEGORIES:
            return _deny(f"category_silenced:{clean_cat or 'empty'}")

        # 2. Never talk over active user speech
        if candidate.user_speaking:
            return _deny("user_actively_speaking")

        # 3. Quiet hours hard fence
        minute_of_day = (
            int(candidate.local_minute_of_day) % 1440
            if candidate.local_minute_of_day is not None
            else _local_minute_from_ts(now)
        )
        if is_in_quiet_hours(minute_of_day, self.config):
            return _deny("quiet_hours_active")

        # 4. Recent interrupt/dismiss backoff
        if now < self._backoff_until:
            return _deny("user_dismiss_backoff_active")

        # 5. Per-category cooldown
        last_ts = self._last_category_ts.get(clean_cat)
        if last_ts is not None and (now - last_ts) < self.config.category_cooldown_s:
            return _deny("category_cooldown_active")

        # 6. Daily proactive card budget
        if rem_cards <= 0:
            return _deny("daily_proactive_card_budget_exhausted")

        # 7. StreamDLM silence-first utility & net-margin threshold
        if utility < self.config.min_utility_score:
            return _deny(f"utility_below_floor:{utility:.2f}<{self.config.min_utility_score:.2f}")
        if net_utility < self.config.min_net_margin:
            return _deny(f"net_utility_below_margin:{net_utility:.2f}<{self.config.min_net_margin:.2f}")

        # 8. Coordinate with DuFlex scene policy: default proactive is `silent_card_only`.
        duflex_mode = choose_output_mode(
            candidate.scene,
            role=candidate.role,
            game_context=candidate.game_context,
            homework=candidate.homework,
        )
        if duflex_mode == STAY_SILENT:
            return _deny("duflex_scene_requires_silence")

        # Only parent/timer reminders may speak proactively when DuFlex allows speech
        # AND speech budget remains; everything else degrades cleanly to `silent_card_only`.
        can_speak = (
            candidate.want_speech
            and duflex_mode == SPEAK_AND_CARD
            and clean_cat in {"parent_reminder", "timer_reminder"}
            and rem_speech > 0
        )
        final_mode: OutputMode = SPEAK_AND_CARD if can_speak else SILENT_CARD_ONLY
        reason = "proactive_speak_allowed" if can_speak else "proactive_silent_card_only"

        if commit_on_allow:
            self.record_proactive_emitted(clean_cat, spoke=can_speak)
            rem_cards = max(0, self.config.max_daily_proactive_cards - self._daily_cards)
            rem_speech = max(0, self.config.max_daily_proactive_speech - self._daily_speech)

        dec = SilenceDecision(
            allowed=True,
            output_mode=final_mode,
            speak=can_speak,
            reason=reason,
            net_utility=net_utility,
            remaining_card_budget=rem_cards,
            remaining_speech_budget=rem_speech,
        )
        self._recent_decisions.append(
            {"ts": int(now), "category": clean_cat, "mode": final_mode, "reason": reason}
        )
        return dec

    def status(self) -> dict[str, Any]:
        now = float(self._clock())
        self._roll_day_if_needed(now)
        return {
            "enabled": True,
            "default_mode": STAY_SILENT,
            "policy": "streamdlm_silence_first",
            "quiet_hours": {
                "start_minute": self.config.quiet_start_minute,
                "end_minute": self.config.quiet_end_minute,
                "active_now": is_in_quiet_hours(_local_minute_from_ts(now), self.config),
            },
            "backoff_active": now < self._backoff_until,
            "daily_budget": {
                "day": self._budget_day,
                "cards_used": self._daily_cards,
                "cards_limit": self.config.max_daily_proactive_cards,
                "speech_used": self._daily_speech,
                "speech_limit": self.config.max_daily_proactive_speech,
            },
            "recent_count": len(self._recent_decisions),
        }


__all__ = [
    "ALWAYS_SILENT_CATEGORIES",
    "ProactiveCandidate",
    "ProactiveSilenceGovernor",
    "SilenceDecision",
    "SilencePolicyConfig",
    "VALID_PROACTIVE_CATEGORIES",
    "is_in_quiet_hours",
]
