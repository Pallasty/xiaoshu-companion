"""Synthetic shadow-only decisions, storage and host invariants."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient

from conftest import parent_headers
from scripts.replay_xacr import AUTO, CASES, replay
from server import app as api
from server import cloud_agent, xacr
from server.household_store import HouseholdStore
from server.router import RouteDecision, parse_cloud_decision


def test_replay_golden_candidates() -> None:
    rows = {case.key: replay(case) for case in CASES}
    assert rows["chat"]["tier"] == "local_qwen4"
    assert rows["quick"]["tier"] == "fast_2b"
    assert rows["coding"]["tier"] == "cloud_fast"
    assert rows["reasoning"]["tier"] == "cloud_flagship"
    assert rows["budget"]["reason"] == "budget"
    assert rows["offline"]["reason"] == "offline" and not rows["offline"]["backend"]
    assert rows["private"]["backend"] == rows["guest"]["backend"] == "local_qwen4"
    assert rows["vision_local"]["reason"] == "vision_local"
    assert rows["lookup"]["tools"] and rows["lookup"]["backend"] == "local_qwen4"
    assert rows["lookup_denied"]["comparison"] == "abstain"
    assert rows["manual"]["backend"] == "freehand_cli" and rows["manual"]["effort"] == "high"
    assert rows["unsupported"]["comparison"] == "abstain"
    assert rows["no_cli"]["reason"] == "desktop_denied"


def test_policy_matrix_and_manual_locks() -> None:
    for backend in ("auto", *xacr.CAPABILITIES, "unknown"):
        for hybrid, budget, desktop, guest, private, consent, lookup in product((False, True), repeat=7):
            policy = xacr.Policy(backend, hybrid, budget, desktop, guest, private, consent, lookup)
            for text, vision in (("详细证明", False), ("详细证明", True), ("联网分析", False)):
                decision = xacr.recommend(text, policy, depth="deep", vision=vision)
                if not decision.backend:
                    assert not decision.tier
                    continue
                assert backend == "auto" or backend == decision.backend
                cap = xacr.CAPABILITIES[decision.backend]
                assert not cap.remote or (hybrid and budget and not guest and not private)
                assert not cap.desktop or desktop
                assert not vision or (cap.vision and (consent or not cap.remote))
                assert not decision.tools or (lookup and cap.tools)
                assert not cap.efforts or decision.effort in cap.efforts
    policy = replace(AUTO, unavailable=frozenset({"codex_exec", "local_qwen4"}))
    assert not xacr.recommend("详细证明", policy).backend


def test_no_prompt_or_untrusted_fields_and_no_false_effort_claims() -> None:
    secret = "synthetic_private_marker"
    advice = xacr.recommend(secret, AUTO, depth=secret, intent=secret)
    assert secret not in json.dumps(advice.compare("local_qwen4", "local_qwen4", secret, fallback=False))
    advice = xacr.recommend("hi", replace(AUTO, backend="freehand_cli"), depth="deep")
    for effort, expected in (("low", "effort_diff"), ("high", "match"), ("", "same_route")):
        row = advice.compare("freehand_cli", "manual", effort, fallback=False)
        assert row["comparison"] == expected
    assert advice.compare("freehand_cli", "manual", "high", fallback=True)["comparison"] == "fallback"
    for raw in ('{"reply":"ok"}', 'invalid'):
        assert parse_cloud_decision(raw, 1, "codex_exec", requested_effort="medium").requested_effort == "medium"


def test_migration_and_parent_only_readback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "logs.db"
    store = HouseholdStore(path)
    kwargs = dict(session_id="s", member_id="child", member_role="child", user_text="", policy_mode="auto",
                  proposed_tier="local_qwen4", resolved_backend="local_qwen4")
    store.record_routing_log(**kwargs)
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE routing_logs DROP COLUMN shadow_json")
    store = HouseholdStore(path)
    store.init_db()
    assert store.list_routing_logs()[0]["shadow"] is None
    shadow = replay(CASES[0])
    store.record_routing_log(**kwargs, shadow=shadow)
    monkeypatch.setattr(api.RUNTIME, "store", store)
    client = TestClient(api.app)
    url = "/api/household/routing_logs"
    assert client.get(url).status_code == 403
    data = client.get(url, headers=parent_headers()).json()
    assert any(row["shadow"] == shadow for row in data["logs"])
    with sqlite3.connect(path) as db:
        db.execute("UPDATE routing_logs SET shadow_json='broken'")
    assert all(row["shadow"] is None for row in store.list_routing_logs())


@pytest.mark.parametrize("enabled", [True, False])
def test_auto_label(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(cloud_agent, "SETTINGS", replace(cloud_agent.SETTINGS, fast_2b_enabled=enabled))
    entry = cloud_agent.describe_cloud_backends()["auto"]
    assert ("2B" in entry["label"]) == enabled


@pytest.mark.parametrize("mode", ["off", "observe", "alternate_off", "alternate", "fault", "cancel"])
def test_shadow_cannot_dispatch_or_commit_stale_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    runtime = api.RUNTIME
    # Member-specific overrides win over global Auto. Never inherit another test's dad lock.
    monkeypatch.setattr(runtime, "store", HouseholdStore(tmp_path / "isolated.db"))
    enabled = mode not in ("off", "alternate_off")
    session = api.SessionRecord("s", member_id="child")
    if mode in ("alternate", "alternate_off"):
        session = api.SessionRecord("s", member_id="dad", member_role="parent")
        monkeypatch.setattr(runtime.controls, "cloud_backend", "auto")
        monkeypatch.setattr(runtime.meter, "cloud_calls_used", 0)
        monkeypatch.setattr(runtime.controls, "cloud_turn_budget", 10)
    ws = Mock(spec=WebSocket)
    marker = "synthetic_private_marker"
    log = Mock(return_value=42)
    monkeypatch.setattr(api, "SETTINGS", replace(api.SETTINGS, fast_2b_enabled=False, xacr_shadow_enabled=enabled))
    monkeypatch.setattr(runtime.controls, "family_daily_mode", True)
    monkeypatch.setattr(runtime.controls, "onkyo_l1_enabled", False)
    monkeypatch.setattr(runtime.controls, "cloud_mode", "hybrid")
    monkeypatch.setattr(runtime.store, "get_member", Mock(return_value=None))
    monkeypatch.setattr(runtime.store, "record_routing_log", log)
    monkeypatch.setattr(api, "record_and_sync_op_logs", AsyncMock())
    monkeypatch.setattr(api, "_stream_tts_reply", AsyncMock())
    monkeypatch.setattr(api, "_record_turn_summary", Mock(return_value=1))
    baseline_budget = runtime.meter.cloud_calls_used
    observer = Mock(wraps=xacr.recommend)
    if mode == "fault":
        observer.side_effect = RuntimeError(marker)
    monkeypatch.setattr(xacr, "recommend", observer)

    async def model(*args: Any, **kwargs: Any) -> RouteDecision:
        assert kwargs["backend"] == "local_qwen4" and not kwargs["allow_cloud_fallback"]
        if mode == "cancel":
            session.advance_turn()
        return RouteDecision("cloud", "happy", "合成答复", None, "", 1, "local_qwen4", requested_effort="off")

    slow = AsyncMock(side_effect=model)
    monkeypatch.setattr(runtime.router, "slow_reason", slow)
    asyncio.run(api._handle_turn(ws, session, 0, raw_text=marker, override_depth="deep"))
    slow.assert_awaited_once()
    assert observer.call_count == int(enabled)
    assert runtime.meter.cloud_calls_used == baseline_budget
    if mode == "cancel":
        log.assert_not_called()
        return
    log.assert_called_once()
    assert session.last_reply == "合成答复" and marker not in json.dumps(log.call_args.kwargs)
    record = log.call_args.kwargs["shadow"]
    if mode == "alternate":
        assert record["tier"] == "cloud_flagship" and record["comparison"] == "route_diff"
        assert record["model"] == runtime.controls.codex_model
        assert log.call_args.kwargs["resolved_backend"] == "local_qwen4"
    elif mode == "observe":
        assert record["comparison"] == "effort_diff" and record["effort"] == "on"
        assert record["requested_effort"] == "off"
    else:
        assert record is None
