"""Tests for Wave 4D (`W4D` / P2): North Star natural-sample observability."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

from fastapi.testclient import TestClient

from server import app as app_mod
from server.bitemporal_memory import BitemporalFamilyMemory
from server.household_store import HouseholdStore
from server.north_star_metrics import compute_north_star_snapshot


def test_empty_db_returns_null_rates_and_zero_synthetic_samples(tmp_path: Path) -> None:
    snap = compute_north_star_snapshot(tmp_path / "missing.db", days=30, now=1_700_000_000)
    assert snap["ok"] is True
    assert snap["governance"]["synthetic_samples_included"] is False
    assert snap["governance"]["raw_numerator_denominator_exposed"] is True
    assert snap["governance"]["read_only"] is True

    m = snap["metrics"]
    assert m["offline_verified_resolution"]["numerator"] == 0
    assert m["offline_verified_resolution"]["denominator"] == 0
    assert m["offline_verified_resolution"]["rate"] is None
    assert m["anti_substitution"]["rate"] is None
    assert m["no_restatement_continuity"]["rate"] is None
    assert m["turn_taking_quality"]["interruption_rate"] is None
    assert m["turn_taking_quality"]["latency_ms"]["p50_total_ms"] is None


def test_north_star_computes_exact_raw_numerators_and_denominators(tmp_path: Path) -> None:
    db_path = tmp_path / "household.db"
    store = HouseholdStore(db_path)
    bt = BitemporalFamilyMemory(db_path)
    now_ts = int(time.time())
    today = now_ts // 86400

    # 3 local turns + 1 cloud turn across 2 devices for child
    store.record_turn(
        member_id="child",
        session_id="s1",
        device_name="honor-pad",
        user_text="恐龙为什么灭绝",
        assistant_text="因为小行星撞击...",
        route="local_qwen4",
        asr_ms=120,
        llm_ms=400,
        total_ms=600,
    )
    store.record_turn(
        member_id="child",
        session_id="s2",
        device_name="desktop-float",
        user_text="3+5等于几",
        assistant_text="先自己数一数",
        route="verified:math",
        asr_ms=100,
        llm_ms=10,
        total_ms=200,
    )
    store.record_turn(
        member_id="parent",
        session_id="s3",
        device_name="phone-sat",
        user_text="调低客厅音量",
        assistant_text="已调低",
        route="instant:onkyo",
        asr_ms=90,
        llm_ms=5,
        total_ms=150,
    )
    store.record_turn(
        member_id="parent",
        session_id="s4",
        device_name="phone-sat",
        user_text="深度总结一下量子力学",
        assistant_text="...",
        route="cloud:codex_exec",
        asr_ms=110,
        llm_ms=1800,
        total_ms=2200,
    )

    # Pedagogy daily row
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(
            """
            INSERT INTO pedagogy_daily
              (day, audience, turns, direct_answer_requests, autonomous_attempts, hints_given, budget_exhausted, affective_input_flags, affective_output_flags)
            VALUES (?, 'child', 10, 4, 3, 5, 0, 0, 0)
            """,
            (today,),
        )

    # Bitemporal facts: 1 active + 1 superseded
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我喜欢看恐龙",
        now=now_ts - 1000,
    )
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我最喜欢三角龙",
        now=now_ts - 100,
    )

    # Routing logs: 2 total, 1 interrupted
    log1 = store.record_routing_log(
        session_id="s1",
        member_id="child",
        member_role="child",
        user_text="a",
        policy_mode="auto",
        proposed_tier="fast_2b",
        resolved_backend="local_qwen4",
    )
    store.record_routing_log(
        session_id="s2",
        member_id="child",
        member_role="child",
        user_text="b",
        policy_mode="auto",
        proposed_tier="fast_2b",
        resolved_backend="local_qwen4",
    )
    store.mark_routing_interrupted(log1)

    snap = compute_north_star_snapshot(db_path, days=30, now=now_ts)
    m = snap["metrics"]

    assert m["offline_verified_resolution"]["numerator"] == 3
    assert m["offline_verified_resolution"]["denominator"] == 4
    assert m["offline_verified_resolution"]["rate"] == 0.75
    assert m["offline_verified_resolution"]["cloud_turns"] == 1

    assert m["anti_substitution"]["numerator"] == 3
    assert m["anti_substitution"]["denominator"] == 4
    assert m["anti_substitution"]["rate"] == 0.75
    assert m["anti_substitution"]["zero_affective_leak_rate"] == 1.0

    assert m["no_restatement_continuity"]["active_family_facts"] == 1
    assert m["no_restatement_continuity"]["historical_transitions"] == 1
    assert m["no_restatement_continuity"]["cross_device_members"] == 1
    assert m["no_restatement_continuity"]["invalid_scope_leaks"] == 0

    assert m["turn_taking_quality"]["interrupted_numerator"] == 1
    assert m["turn_taking_quality"]["routing_denominator"] == 2
    assert m["turn_taking_quality"]["interruption_rate"] == 0.5
    assert m["turn_taking_quality"]["latency_ms"]["sample_count"] == 4
    assert m["turn_taking_quality"]["latency_ms"]["p50_total_ms"] == 400


def test_parent_north_star_endpoint_requires_auth_and_exposes_snapshot() -> None:
    client = TestClient(app_mod.app)

    # Unauthorized caller rejected
    r_unauth = client.get("/api/parent/north_star")
    assert r_unauth.status_code == 403

    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    r_ok = client.get("/api/parent/north_star?days=14", headers=headers)
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["ok"] is True
    assert body["window_days"] == 14
    assert body["governance"]["synthetic_samples_included"] is False
    assert "offline_verified_resolution" in body["metrics"]
    assert "anti_substitution" in body["metrics"]
    assert "no_restatement_continuity" in body["metrics"]
    assert "turn_taking_quality" in body["metrics"]

    # Also exposed in /api/parent/status
    r_status = client.get("/api/parent/status", headers=headers)
    assert r_status.status_code == 200
    assert "north_star" in r_status.json()
