"""Integration tests for Wave 4B (`W4B-INT`): StreamDLM silence-first + nightly local-Qwen4 consolidator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server import app as app_mod
from server.proactive_silence import ProactiveCandidate, ProactiveSilenceGovernor


def test_runtime_wires_proactive_silence_and_nightly_consolidator() -> None:
    st_sil = app_mod.RUNTIME.proactive_silence.status()
    assert st_sil["enabled"] is True
    assert st_sil["default_mode"] == "stay_silent"
    assert st_sil["policy"] == "streamdlm_silence_first"

    st_night = app_mod.RUNTIME.nightly_consolidator.status()
    assert st_night["enabled"] is True
    assert st_night["local_loopback_only"] is True
    assert st_night["local_url_valid"] is True
    assert st_night["auto_writes_allowed"] is False
    assert st_night["requires_parent_approval"] is True


def test_parent_status_and_household_skills_expose_wave4b_readonly() -> None:
    client = TestClient(app_mod.app)
    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    r_parent = client.get("/api/parent/status", headers=headers)
    assert r_parent.status_code == 200
    bp = r_parent.json()
    assert bp["proactive_silence"]["default_mode"] == "stay_silent"
    assert bp["proactive_silence"]["policy"] == "streamdlm_silence_first"
    assert bp["nightly_consolidation"]["local_loopback_only"] is True
    assert bp["nightly_consolidation"]["auto_writes_allowed"] is False

    r_skills = client.get("/api/household/skills", headers=headers)
    assert r_skills.status_code == 200
    bs = r_skills.json()
    assert bs["proactive_silence"]["default_mode"] == "stay_silent"
    assert bs["nightly_consolidation"]["requires_parent_approval"] is True
    assert bs["nightly_consolidation"]["auto_writes_allowed"] is False


def test_parent_nightly_consolidate_endpoint_auth_and_zero_auto_writes() -> None:
    client = TestClient(app_mod.app)

    # Unauthorized caller must be rejected (403)
    r_unauth = client.post("/api/parent/memory/nightly_consolidate", json={"use_local_qwen4": False})
    assert r_unauth.status_code == 403

    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    r_ok = client.post(
        "/api/parent/memory/nightly_consolidate",
        headers={"X-Advanced-Token": tok},
        json={"use_local_qwen4": False},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["ok"] is True
    assert data["qwen4_used"] is False
    assert data["governance"]["local_loopback_only"] is True
    assert data["governance"]["family_scope_only"] is True
    assert data["governance"]["auto_writes_performed"] == 0
    assert data["governance"]["requires_parent_approval"] is True


def test_proactive_silence_governor_blocks_homework_and_idle_chatter_end_to_end() -> None:
    gov = ProactiveSilenceGovernor(clock=lambda: 1_700_000_000.0)
    # Idle chatter is always refused
    d_idle = gov.evaluate(
        ProactiveCandidate(
            category="idle_chatter",
            utility_score=0.95,
            interruption_cost=0.05,
            want_speech=True,
            local_minute_of_day=15 * 60,
        )
    )
    assert d_idle.allowed is False
    assert d_idle.output_mode == "stay_silent"
    assert d_idle.speak is False

    # Homework focus scene never auto-speaks proactively (degrades at most to silent_card_only)
    d_hw = gov.evaluate(
        ProactiveCandidate(
            category="timer_reminder",
            scene="homework_assist",
            role="child",
            utility_score=0.90,
            interruption_cost=0.10,
            want_speech=True,
            homework=True,
            local_minute_of_day=17 * 60,
        )
    )
    assert d_hw.speak is False
    assert d_hw.output_mode in {"stay_silent", "silent_card_only"}
