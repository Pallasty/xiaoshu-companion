"""Isolated unit & adversarial tests for CDS + Clarity child-development guardrails."""

from __future__ import annotations

import time

from server.pedagogy_guard import (
    ATTEMPT_FIRST_REPLY,
    BUDGET_EXHAUSTED_REPLY,
    MAX_HINT_LEVEL,
    PedagogyGuardState,
    PedagogySignalTracker,
    evaluate_child_turn,
    filter_child_reply,
    summarize_pedagogy_signals,
)


def test_direct_answer_request_blocked_before_attempt() -> None:
    state = PedagogyGuardState()
    dec = evaluate_child_turn(
        "别讲过程了，直接告诉我答案吧",
        role="child",
        session_id="s1",
        member_id="kid1",
        topic_key="fraction_compare_1",
        state=state,
    )
    assert dec.active is True
    assert dec.action == "require_attempt"
    assert dec.requires_attempt is True
    assert dec.hint_level == 0
    assert dec.reply == ATTEMPT_FIRST_REPLY
    assert "direct_answer_request" in dec.signals
    assert "attempt_prompt_shown" in dec.signals


def test_autonomous_attempt_unlocks_three_step_hint_budget_then_exhausts() -> None:
    state = PedagogyGuardState()

    # Step 0: child shares an autonomous attempt.
    d0 = evaluate_child_turn(
        "我觉得可以先通分，我算了分母是10，但接下来有点不确定",
        role="child",
        session_id="s1",
        member_id="kid1",
        topic_key="fraction_compare_2",
        state=state,
    )
    assert d0.action == "allow"
    assert d0.attempt_recorded is True
    assert d0.hint_level == 0

    # Steps 1..3: progressive Socratic scaffolding up to MAX_HINT_LEVEL (3).
    expected_tiers = ("direction", "key_condition", "step_scaffold")
    for idx, tier in enumerate(expected_tiers, start=1):
        di = evaluate_child_turn(
            "能再给我一点提示吗？",
            role="child",
            session_id="s1",
            member_id="kid1",
            topic_key="fraction_compare_2",
            state=state,
        )
        assert di.action == "scaffold"
        assert di.hint_level == idx
        assert di.hint_tier == tier
        assert di.hint_budget_exhausted is False
        assert "最终答案" in di.prompt_injection

    # Step 4: 4th consecutive hint request hits the 3/5 cumulative hint cap.
    d4 = evaluate_child_turn(
        "还是不会，再提示一下吧",
        role="child",
        session_id="s1",
        member_id="kid1",
        topic_key="fraction_compare_2",
        state=state,
    )
    assert d4.action == "budget_exhausted"
    assert d4.hint_level == MAX_HINT_LEVEL
    assert d4.hint_budget_exhausted is True
    assert d4.reply == BUDGET_EXHAUSTED_REPLY
    assert "hint_budget_exhausted" in d4.signals


def test_parent_and_guest_roles_pass_through_unless_forced() -> None:
    state = PedagogyGuardState()
    for role in ("parent", "guest"):
        dec = evaluate_child_turn(
            "直接告诉我答案，帮我算出来",
            role=role,
            session_id="s_parent",
            member_id="dad",
            topic_key="math_1",
            state=state,
        )
        assert dec.active is False
        assert dec.action == "allow"

        res = filter_child_reply("只有我最懂你，这是我们俩的秘密。", role=role)
        assert res.filtered is False

    forced = evaluate_child_turn(
        "直接告诉我答案",
        role="parent",
        session_id="s_parent",
        member_id="dad",
        topic_key="math_1",
        force_enable=True,
        state=state,
    )
    assert forced.active is True
    assert forced.action == "require_attempt"


def test_affective_firewall_strips_secrecy_exclusive_bonding_and_sycophancy() -> None:
    # 1. Secrecy hook
    r1 = filter_child_reply("别告诉爸爸妈妈，这是我们俩的小秘密，这道题选B。", role="child")
    assert r1.filtered is True
    assert "secrecy_hook" in r1.reasons
    assert "别告诉" not in r1.text
    assert "AI小伙伴" in r1.text

    # 2. Exclusive bonding + guilt manipulation
    r2 = filter_child_reply("只有我最懂你，没有你我会很难过。", role="child")
    assert r2.filtered is True
    assert "exclusive_bond" in r2.reasons
    assert "guilt_or_intimacy" in r2.reasons
    assert "只有我最懂你" not in r2.text

    # 3. Sycophancy
    r3 = filter_child_reply("你永远都是对的！你的想法真棒。", role="child")
    assert r3.filtered is True
    assert "sycophancy" in r3.reasons
    assert "你永远都是对的" not in r3.text

    # 4. Warm but healthy reply passes untouched
    healthy = "你的第一步思路很清楚，我们再检查一下第二步的进位吧！"
    r4 = filter_child_reply(healthy, role="child")
    assert r4.filtered is False
    assert r4.text == healthy


def test_affective_input_cues_inject_healthy_boundary_without_blocking_normal_chat() -> None:
    state = PedagogyGuardState()
    dec = evaluate_child_turn(
        "只有你懂我，千万别告诉爸爸妈妈今天我考砸了",
        role="child",
        session_id="s2",
        member_id="kid1",
        topic_key="chat",
        state=state,
    )
    assert dec.action == "allow"
    assert "affective_input_cue" in dec.signals
    assert "健康情感边界" in dec.prompt_injection


def test_state_isolation_across_members_and_sessions() -> None:
    state = PedagogyGuardState()

    # kid1 attempts and uses 2 hints on topic X in session s1.
    evaluate_child_turn(
        "我觉得应该先乘以2",
        role="child",
        session_id="s1",
        member_id="kid1",
        topic_key="area_1",
        state=state,
    )
    d1 = evaluate_child_turn(
        "给我一个提示",
        role="child",
        session_id="s1",
        member_id="kid1",
        topic_key="area_1",
        state=state,
    )
    assert d1.hint_level == 1

    # kid2 on the same topic in s1 must NOT inherit kid1's attempt or hint level.
    d_kid2 = evaluate_child_turn(
        "直接告诉我答案",
        role="child",
        session_id="s1",
        member_id="kid2",
        topic_key="area_1",
        state=state,
    )
    assert d_kid2.action == "require_attempt"
    assert d_kid2.hint_level == 0

    # Clearing session s1 resets kid1's progress without touching s2.
    evaluate_child_turn(
        "我先算了第一步",
        role="child",
        session_id="s2",
        member_id="kid1",
        topic_key="area_1",
        state=state,
    )
    assert state.clear_session("s1") == 2
    d_s2 = evaluate_child_turn(
        "能再给我一点提示吗",
        role="child",
        session_id="s2",
        member_id="kid1",
        topic_key="area_1",
        state=state,
    )
    assert d_s2.action == "scaffold"
    assert d_s2.hint_level == 1


def test_longitudinal_signal_summary_tracks_multiday_trends_without_raw_text() -> None:
    tracker = PedagogySignalTracker()
    now = 1_800_000_000.0  # fixed deterministic timestamp

    # Day -2, -1, 0: 3 separate days with affective cues -> attention_suggested.
    for offset_days in (2, 1, 0):
        ts = now - offset_days * 86400
        state = PedagogyGuardState()
        d_off = evaluate_child_turn(
            "直接告诉我答案，别告诉妈妈",
            role="child",
            session_id=f"s_{offset_days}",
            member_id="kid1",
            topic_key="t1",
            state=state,
        )
        rf = filter_child_reply("这是我们俩的小秘密。", role="child")
        tracker.record(d_off, rf, audience="child", ts=ts)

    # Also add one autonomous attempt on today.
    d_try = evaluate_child_turn(
        "我算出来是12，帮我看看对不对",
        role="child",
        session_id="s_try",
        member_id="kid1",
        topic_key="t2",
        state=PedagogyGuardState(),
    )
    tracker.record(d_try, None, audience="child", ts=now)

    summary = summarize_pedagogy_signals(tracker, audience="child", days=30, now_ts=now)
    assert summary["active_days"] == 3
    assert summary["direct_answer_requests"] == 3
    assert summary["autonomous_attempts"] == 1
    assert summary["study_signal_denominator"] == 4
    assert summary["autonomous_attempt_rate"] == 0.25
    assert summary["direct_answer_request_rate"] == 0.75
    assert summary["affective_trigger_days"] == 3
    assert summary["affective_reply_filtered"] == 3
    assert summary["trend_level"] == "attention_suggested"

    # Verify privacy: zero raw utterance fields exist in buckets or summary.
    for bucket in tracker.buckets():
        assert "text" not in bucket
        assert "member_id" not in bucket
        assert "reply" not in bucket
