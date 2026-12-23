"""Only temporary databases, synthetic prompts and mock generation."""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from scripts.migrate_family_memory import migrate, rows
from server.ab_bridge import AgentBridgeAdapter, allowed_scopes_for
from server.app import RUNTIME, app
from server.household_store import HouseholdStore
from server.memory_policy import durable_fact
from server.router import RouteDecision


def test_scope_before_relevance_and_no_padding(tmp_path: Path) -> None:
    db = tmp_path / "source.db"
    ab = AgentBridgeAdapter(db_path=str(db))
    scopes = allowed_scopes_for("alice", "child")

    async def scenario() -> None:
        for key, scope, content in [
            ("old", scopes[0], "星图 anchorword 喜欢三角龙"),
            ("shared", "family:shared", "家庭公用显微镜"),
            ("science", scopes[0], "我喜欢科学"),
            ("forbidden", "family:parent", "anchorword 三角龙"),
            ("sibling", "family:member:bob", "anchorword 三角龙"),
            *((f"n{i}", scopes[0], f"other{i}") for i in range(7)),
        ]:
            assert (await ab.save_family_memory(scope=scope, content=content, key=key))[0]
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE memories SET updated_at=1 WHERE key='old'")
        for q, expected in [("anchorword", ["old"]), ("三角龙", ["old"]),
                            ("能讲讲三角龙吗", ["old"]), ("显微镜", ["shared"]),
                            ("能讲讲科学吗", ["science"]), ("找不到这个主题", []), ("", [])]:
            hits = await ab.search_family_memories(query=q, allowed_scopes=scopes)
            assert [hit.key for hit in hits] == expected
        assert ab.memory_ready()

    asyncio.run(scenario())
    dest = tmp_path / "private/state.db"
    assert migrate(db, dest, Path(ab.cli_bin)) == 12
    assert rows(db) == rows(dest)
    with pytest.raises(ValueError):
        migrate(db, dest, Path(ab.cli_bin))


def test_search_envelope_and_scope() -> None:
    item = dict(kind="family_memory", status="active", key="k", content="ok", scope="family:shared")
    raw = json.dumps([{"record": dict(item, scope="family:parent"), "score": 1},
                      {"record": item, "score": 0.9},
                      {"record": dict(item, status="superseded")},
                      dict(item, kind="companion_op_log"), {"record": None}])
    assert [m.key for m in AgentBridgeAdapter._parse_items(raw, {"family:shared"})] == ["k"]
    with pytest.raises(ValueError):
        AgentBridgeAdapter(db_path="")


@pytest.mark.parametrize("text,role,mode,expected", [
    ("我喜欢太空", "child", None, ""),
    ("请记住，我喜欢太空。", "child", None, "我喜欢太空"),
    ("我在练习钢琴", "child", "stable", "我在练习钢琴"),
    ("记住我喜欢太空", "guest", "stable", ""),
    ("记住我喜欢太空", "child", "history_only", ""),
    ("记住我喜欢太空，我住在某地", "child", "stable", ""),
    ("记住我的电话是12345", "child", "explicit", ""),
    ("我今天不开心", "child", "stable", ""),
    ("他说我喜欢太空", "child", "stable", ""),
    ("我喜欢太空吗？", "child", "stable", ""),
])
def test_local_promotion(text: str, role: str, mode: str | None, expected: str) -> None:
    assert durable_fact(text, role, mode) == expected


def test_expiry_and_custom_mode(tmp_path: Path) -> None:
    db = tmp_path / "local.db"
    store = HouseholdStore(db, retention_days=90)
    assert store.retention_days == 30
    assert store.set_member_ai_prefs("child", {"memory_mode": "history_only"})
    assert store.resolve_member("child").effective_ai_prefs()["memory_mode"] == "history_only"
    store.set_member_ai_prefs("child", {"memory_mode": "typo"})
    assert store.resolve_member("child").effective_ai_prefs()["memory_mode"] == "history_only"
    assert not durable_fact("记住我喜欢围棋", "child", "typo")
    now = 2_000_000_000
    for days in (29, 31):
        store.record_turn(member_id="child", session_id="s", device_name="p", user_text="test",
                          assistant_text="reply", route="local", created_at=now - days * 86400)
    assert store.purge_expired_turns(now_ts=now) == 1
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT created_at FROM turns").fetchall() == [(now - 29 * 86400,)]


def test_direct_qwen_turn_no_raw_audit(tmp_path: Path) -> None:
    from server import app as application

    ab = AgentBridgeAdapter(db_path=str(tmp_path / "family.db"))
    store = HouseholdStore(tmp_path / "household.db")
    decision = RouteDecision("cloud", "happy", "synthetic-answer", None, "", 5, "local_qwen4",
                             memory_note="untrusted-private-detail")
    with (
        patch.object(application, "SETTINGS", replace(application.SETTINGS, fast_2b_enabled=False)),
        patch.object(RUNTIME, "store", store), patch.object(RUNTIME, "ab", ab),
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", AsyncMock()) as fast,
        patch.object(RUNTIME.router, "slow_reason", AsyncMock(return_value=decision)) as slow,
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFF", 1))),
        patch.object(RUNTIME.controls, "cloud_backend", "auto"),
    ):
        with TestClient(app, headers=parent_headers()).websocket_connect("/ws/companion") as ws:
            ws.receive_json()
            for prompt in ["这次只是闲聊", "记住我喜欢太空", "我最喜欢的太空故事是什么"]:
                ws.send_json({"type": "text_turn", "text": prompt})
                while (msg := ws.receive_json()).get("type") != "turn_done":
                    assert msg["type"] != "error"
        fast.assert_not_awaited()
        assert slow.await_count == 2  # Explicit saves are acknowledged by the store itself.
        assert slow.await_args.kwargs["backend"] == "local_qwen4"
        assert slow.await_args.args[1].memory_snippets == ["[family:member:child] 我喜欢太空"]
    with sqlite3.connect(ab.db_path) as conn:
        assert conn.execute("SELECT content FROM memories WHERE kind='family_memory'").fetchall() == [
            ("我喜欢太空",)
        ]
        for body, in conn.execute("SELECT content FROM memories WHERE kind='companion_op_log'"):
            assert "synthetic-answer" not in body and "闲聊" not in body


def test_local_replay_reports_semantic_failure() -> None:
    from scripts.replay_local import classify

    picked = "after dedupe + size guard: 2 clusters to summarize\n"
    written = "done — 1 summary memories written"
    reject = "  apply failed: faithfulness gate rejected (score below threshold)\n"
    success, metrics = classify(picked + reject + written, 0)
    assert success and metrics["rejected"] == metrics["written"] == 1
    assert not classify(picked + "  LLM consolidation failed: parsing\n" + written, 0)[0]
    assert not classify(picked + written, 0)[0]
    assert not classify(picked + reject + written, 1)[0]
    assert not classify("", 0)[0]
    assert classify("after dedupe + size guard: 0 clusters to summarize", 0)[0]


def test_maintenance_preserves_checks_without_silent_failure() -> None:
    from scripts.ab_maintenance import DECAY, REPLAY, STEPS, render

    prefix = "ExecStart=-%h/.local/bin/agent-bridge.real dream "
    body = render(DECAY, "\n".join(prefix + step for step in STEPS))
    assert "ExecStart=-" not in body and body.count("ExecStart=") == len(STEPS) + 1
    assert "AGENT_BRIDGE_DB=%h/.agent-bridge-secure/data/agent-bridge/state.db" in body
    with pytest.raises(ValueError):
        render(DECAY, prefix + "decay-unused")
    local = render(REPLAY, prefix + "replay")
    assert "AGENT_BRIDGE_LLM_FALLBACK=0" in local and "127.0.0.1:18082" in local
    assert "IPAddressDeny=any" in local and "replay_local.py" in local
