"""Tests for Wave 4C (`W4C`): nightly proposal pending-queue approval loop + StreamDLM broadcast/eval gate."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server import app as app_mod
from server.bitemporal_memory import BitemporalFamilyMemory, EvidenceAccumulator
from server.household_store import HouseholdStore
from server.nightly_consolidator import (
    NightlyFamilyMemoryConsolidator,
    enqueue_nightly_proposals,
)


def test_enqueue_nightly_proposals_dedup_and_zero_bitemporal_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "household.db"
    store = HouseholdStore(db_path)
    bt = BitemporalFamilyMemory(db_path)
    ev = EvidenceAccumulator(db_path, min_distinct_evidence=2)
    t0 = 1_700_000_000

    # Stale fact + 2 verified observations on 天文
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我喜欢看恐龙",
        t_valid_from=t0 - 120 * 86400,
        now=t0 - 120 * 86400,
    )
    assert ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我喜欢看天文",
        now=t0 - 300,
    ).accepted
    assert ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我最近在学习天文",
        now=t0 - 100,
    ).ready_for_promotion

    cons = NightlyFamilyMemoryConsolidator(db_path, stale_days=90, clock=lambda: float(t0))
    report = asyncio.run(cons.run(use_local_qwen4=False))
    assert len(report.proposals) >= 2
    assert report.auto_writes_performed == 0

    # First enqueue inserts pending rows, never mutates bitemporal_facts
    first = enqueue_nightly_proposals(report, store)
    assert first["enqueued_count"] == len(report.proposals)
    assert first["skipped_duplicates"] == 0
    assert first["auto_writes_performed"] == 0
    assert len(bt.query_current("family:member:parent")) == 0
    assert len(bt.query_current("family:member:child")) == 1

    # Second enqueue is 100% deduplicated
    second = enqueue_nightly_proposals(report, store)
    assert second["enqueued_count"] == 0
    assert second["skipped_duplicates"] == len(report.proposals)


def test_parent_nightly_consolidate_enqueue_and_approve_applies_to_bitemporal(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "w4c_api.db"
    store = HouseholdStore(db_path)
    bt = BitemporalFamilyMemory(db_path)
    ev = EvidenceAccumulator(db_path, min_distinct_evidence=2)
    t0 = int(time.time())

    # 1 stale fact (child/恐龙) + 2 distinct verified observations (parent/天文)
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我喜欢看恐龙",
        t_valid_from=t0 - 150 * 86400,
        now=t0 - 150 * 86400,
    )
    ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我喜欢看天文",
        now=t0 - 500,
    )
    ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我最近在学习天文",
        now=t0 - 200,
    )

    monkeypatch.setattr(app_mod.RUNTIME, "store", store)
    monkeypatch.setattr(app_mod.RUNTIME, "bitemporal", bt)
    monkeypatch.setattr(
        app_mod.RUNTIME,
        "nightly_consolidator",
        NightlyFamilyMemoryConsolidator(db_path, stale_days=90, clock=lambda: float(t0)),
    )

    async def _fake_save_family_memory(*, scope: str, content: str, tags: list[str] | None = None):
        return True, f"saved:{scope}"

    monkeypatch.setattr(app_mod.RUNTIME.ab, "save_family_memory", _fake_save_family_memory)

    client = TestClient(app_mod.app)
    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    # Trigger nightly consolidation with enqueue_pending=True
    r = client.post(
        "/api/parent/memory/nightly_consolidate",
        headers=headers,
        json={"use_local_qwen4": False, "enqueue_pending": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["governance"]["auto_writes_performed"] == 0
    assert body["enqueued"]["enqueued_count"] >= 2

    # List pending proposals
    r_list = client.get("/api/household/proposals?status=pending", headers=headers)
    assert r_list.status_code == 200
    props = r_list.json()["proposals"]
    by_nkind = {p["payload"].get("nightly_kind"): p for p in props}
    assert "promote_verified_evidence" in by_nkind
    assert "flag_stale_fact" in by_nkind

    # Approve promote_verified_evidence -> records into bitemporal_facts
    p_promote = by_nkind["promote_verified_evidence"]
    r_app1 = client.post(f"/api/household/proposals/{p_promote['id']}/approve", headers=headers)
    assert r_app1.status_code == 200
    assert r_app1.json()["applied"]["bitemporal_recorded"] is True
    parent_facts = bt.query_current("family:member:parent")
    assert any(f.topic == "天文" for f in parent_facts)

    # Approve flag_stale_fact -> withdraws stale fact without erasing history
    p_stale = by_nkind["flag_stale_fact"]
    r_app2 = client.post(f"/api/household/proposals/{p_stale['id']}/approve", headers=headers)
    assert r_app2.status_code == 200
    assert r_app2.json()["applied"]["bitemporal_withdrawn"] is True
    assert bt.query_current("family:member:child") == []
    # Historical lineage preserved
    assert len(bt.growth_timeline("family:member:child")) == 1


def test_parent_proactive_evaluate_and_broadcast_silence_gate() -> None:
    client = TestClient(app_mod.app)

    # Auth required
    r_unauth = client.post("/api/parent/proactive/evaluate", json={"category": "idle_chatter"})
    assert r_unauth.status_code == 403

    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    # Idle chatter always stays silent
    r_idle = client.post(
        "/api/parent/proactive/evaluate",
        headers=headers,
        json={
            "category": "idle_chatter",
            "utility_score": 0.99,
            "interruption_cost": 0.01,
            "want_speech": True,
            "local_minute_of_day": 15 * 60,
        },
    )
    assert r_idle.status_code == 200
    d_idle = r_idle.json()["decision"]
    assert d_idle["allowed"] is False
    assert d_idle["output_mode"] == "stay_silent"

    # Broadcast with respect_silence_governor=True blocks quiet-hours non-emergency
    r_bcast_quiet = client.post(
        "/api/household/broadcast",
        headers=headers,
        json={
            "category": "parent_reminder",
            "message": "记得喝水",
            "respect_silence_governor": True,
            "override_dnd": False,
            "local_minute_of_day": 23 * 60,
        },
    )
    assert r_bcast_quiet.status_code == 200
    bq = r_bcast_quiet.json()
    assert bq["ok"] is False
    assert "silence_governor_blocked:quiet_hours_active" in bq["reason"]
