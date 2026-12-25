"""Isolated unit tests for Wave 4B StreamDLM silence-first proactive governor."""

from __future__ import annotations

from datetime import datetime

import pytest

from server.duflex_policy import SILENT_CARD_ONLY, SPEAK_AND_CARD, STAY_SILENT
from server.proactive_silence import (
    ProactiveCandidate,
    ProactiveSilenceGovernor,
    SilencePolicyConfig,
    is_in_quiet_hours,
)


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute).timestamp()


def test_quiet_hours_fence_and_emergency_authorization() -> None:
    cfg = SilencePolicyConfig()  # 21:30 .. 07:30
    assert is_in_quiet_hours(22 * 60, cfg) is True
    assert is_in_quiet_hours(6 * 60 + 45, cfg) is True
    assert is_in_quiet_hours(14 * 60, cfg) is False

    gov = ProactiveSilenceGovernor(cfg, clock=lambda: _ts(2026, 12, 25, 22, 15))
    night_nudge = gov.evaluate(
        ProactiveCandidate(
            category="parent_reminder",
            utility_score=0.95,
            interruption_cost=0.10,
            want_speech=True,
        )
    )
    assert night_nudge.allowed is False
    assert night_nudge.output_mode == STAY_SILENT
    assert night_nudge.reason == "quiet_hours_active"

    # Unauthorized emergency alert MUST be denied
    unauth_emerg = gov.evaluate(
        ProactiveCandidate(category="emergency_alert", parent_authorized=False)
    )
    assert unauth_emerg.allowed is False
    assert unauth_emerg.output_mode == STAY_SILENT

    # Parent-authorized emergency alert penetrates quiet hours
    auth_emerg = gov.evaluate(
        ProactiveCandidate(category="emergency_alert", parent_authorized=True)
    )
    assert auth_emerg.allowed is True
    assert auth_emerg.output_mode == SPEAK_AND_CARD
    assert auth_emerg.speak is True


def test_idle_chatter_unknown_category_and_active_speech_always_silent() -> None:
    gov = ProactiveSilenceGovernor(clock=lambda: _ts(2026, 12, 25, 15, 0))

    for cat in ("idle_chatter", "random_upsell", ""):
        dec = gov.evaluate(
            ProactiveCandidate(category=cat, utility_score=0.99, interruption_cost=0.0)
        )
        assert dec.allowed is False
        assert dec.output_mode == STAY_SILENT

    speaking_dec = gov.evaluate(
        ProactiveCandidate(
            category="timer_reminder",
            utility_score=0.95,
            interruption_cost=0.05,
            want_speech=True,
            user_speaking=True,
        )
    )
    assert speaking_dec.allowed is False
    assert speaking_dec.reason == "user_actively_speaking"


def test_user_interrupt_and_dismiss_trigger_backoff_then_recover() -> None:
    now = [_ts(2026, 12, 25, 15, 0)]
    gov = ProactiveSilenceGovernor(
        SilencePolicyConfig(backoff_after_dismiss_s=1200.0),
        clock=lambda: now[0],
    )
    gov.record_user_interrupt()

    blocked = gov.evaluate(
        ProactiveCandidate(
            category="rest_eye_break",
            utility_score=0.90,
            interruption_cost=0.10,
        )
    )
    assert blocked.allowed is False
    assert blocked.reason == "user_dismiss_backoff_active"

    # Advance 21 minutes -> backoff expires
    now[0] += 1260.0
    allowed = gov.evaluate(
        ProactiveCandidate(
            category="rest_eye_break",
            utility_score=0.90,
            interruption_cost=0.10,
        )
    )
    assert allowed.allowed is True
    assert allowed.output_mode == SILENT_CARD_ONLY
    assert allowed.speak is False


def test_homework_and_game_focus_never_auto_speak_proactively() -> None:
    gov = ProactiveSilenceGovernor(clock=lambda: _ts(2026, 12, 25, 16, 0))

    hw = gov.evaluate(
        ProactiveCandidate(
            category="parent_reminder",
            scene="homework",
            homework=True,
            utility_score=0.92,
            interruption_cost=0.15,
            want_speech=True,
        )
    )
    assert hw.allowed is True
    assert hw.output_mode == SILENT_CARD_ONLY
    assert hw.speak is False

    game = gov.evaluate(
        ProactiveCandidate(
            category="timer_reminder",
            scene="prism_optics",
            game_context=True,
            utility_score=0.92,
            interruption_cost=0.15,
            want_speech=True,
        )
    )
    assert game.allowed is True
    assert game.output_mode == SILENT_CARD_ONLY
    assert game.speak is False


def test_streamdlm_utility_floor_and_net_margin_gate() -> None:
    gov = ProactiveSilenceGovernor(clock=lambda: _ts(2026, 12, 25, 14, 0))

    low_util = gov.evaluate(
        ProactiveCandidate(category="learning_nudge", utility_score=0.50, interruption_cost=0.05)
    )
    assert low_util.allowed is False
    assert low_util.reason.startswith("utility_below_floor:")

    high_cost = gov.evaluate(
        ProactiveCandidate(category="learning_nudge", utility_score=0.75, interruption_cost=0.65)
    )
    assert high_cost.allowed is False
    assert high_cost.reason.startswith("net_utility_below_margin:")


def test_category_cooldown_daily_budgets_and_midnight_reset() -> None:
    now = [_ts(2026, 12, 25, 10, 0)]
    cfg = SilencePolicyConfig(
        category_cooldown_s=1800.0,
        max_daily_proactive_cards=2,
        max_daily_proactive_speech=1,
    )
    gov = ProactiveSilenceGovernor(cfg, clock=lambda: now[0])

    # 1st: spoken reminder consumes 1 card + 1 speech
    d1 = gov.evaluate(
        ProactiveCandidate(
            category="parent_reminder",
            utility_score=0.90,
            interruption_cost=0.10,
            want_speech=True,
        ),
        commit_on_allow=True,
    )
    assert d1.allowed is True and d1.output_mode == SPEAK_AND_CARD and d1.speak is True

    # Immediate repeat of same category -> cooldown blocked
    d_cool = gov.evaluate(
        ProactiveCandidate(
            category="parent_reminder",
            utility_score=0.95,
            interruption_cost=0.10,
            want_speech=True,
        )
    )
    assert d_cool.allowed is False and d_cool.reason == "category_cooldown_active"

    # 2nd: different category with want_speech=True -> speech budget exhausted, degrades to silent card
    d2 = gov.evaluate(
        ProactiveCandidate(
            category="timer_reminder",
            utility_score=0.90,
            interruption_cost=0.10,
            want_speech=True,
        ),
        commit_on_allow=True,
    )
    assert d2.allowed is True and d2.output_mode == SILENT_CARD_ONLY and d2.speak is False

    # 3rd: card budget exhausted -> stay_silent
    d3 = gov.evaluate(
        ProactiveCandidate(
            category="rest_eye_break",
            utility_score=0.95,
            interruption_cost=0.05,
        )
    )
    assert d3.allowed is False and d3.reason == "daily_proactive_card_budget_exhausted"

    # Next day -> budget resets
    now[0] = _ts(2026, 12, 26, 10, 0)
    d_next = gov.evaluate(
        ProactiveCandidate(
            category="parent_reminder",
            utility_score=0.90,
            interruption_cost=0.10,
            want_speech=True,
        )
    )
    assert d_next.allowed is True and d_next.output_mode == SPEAK_AND_CARD
