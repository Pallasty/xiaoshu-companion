"""Tests for role-based UI profiles, voiceprint target selector, and parent-only agent policies."""
from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.cloud_agent import HostToolExecutor
from server.household_store import HouseholdStore
from server.parent_workspace import (
    is_forbidden_sensitive_path,
    parent_fs_read,
    parent_fs_write,
    query_node_tasks,
    validate_policy_path,
)


def _make_fake_ab_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            runtime_id TEXT,
            cwd TEXT,
            started_at INTEGER,
            ended_at INTEGER,
            exit_code INTEGER,
            proc_pid INTEGER
        );
        CREATE TABLE plans (
            plan_id TEXT PRIMARY KEY,
            title TEXT,
            steps_json TEXT,
            updated_at INTEGER
        );
        CREATE TABLE agent_presence (
            session_id TEXT PRIMARY KEY,
            name TEXT,
            node TEXT,
            project TEXT,
            role TEXT,
            cwd TEXT,
            last_heartbeat_at INTEGER
        );
        """
    )
    conn.execute(
        "INSERT INTO sessions VALUES ('sess-live-1', 'codex', '/Data/CascadeProjects/agent-bridge', 1000, NULL, NULL, 4242)"
    )
    conn.execute(
        "INSERT INTO sessions VALUES ('sess-done-1', 'claude', '/Data/CascadeProjects/xiaoshu-companion', 900, 950, 0, 1111)"
    )
    steps = json.dumps(
        [
            {"id": "1", "title": "Build backend", "status": "done"},
            {"id": "2", "title": "Verify Pad UI", "status": "in_progress"},
        ]
    )
    conn.execute("INSERT INTO plans VALUES ('plan-1', 'UI Upgrade', ?, 1005)", (steps,))
    conn.execute(
        "INSERT INTO agent_presence VALUES ('sess-live-1', 'cedric-worker', 'aio2', 'xiaoshu-companion', 'builder', '/Data/CascadeProjects/xiaoshu-companion', 1010)"
    )
    conn.commit()
    conn.close()
    return path


def test_default_ui_profiles_and_persistence(tmp_path: Path):
    store = HouseholdStore(tmp_path / "household.db")
    members = {m.member_id: m.to_dict() for m in store.list_members()}
    assert members["child"]["ui_profile"] == "child_easy"
    assert members["mom"]["ui_profile"] == "hold_to_talk"
    assert members["dad"]["ui_profile"] == "parent_pro"

    cedric = store.upsert_member(member_id="cedric", display_name="Cedric", role="parent")
    assert cedric.effective_ui_profile() == "parent_pro"
    assert cedric.effective_agent_policy() == {
        "read_paths": [],
        "write_paths": [],
        "allow_node_tasks": True,
    }

    updated = store.set_member_preferences("mom", ui_profile="parent_pro")
    assert updated is not None
    assert updated.effective_ui_profile() == "parent_pro"

    with pytest.raises(ValueError):
        store.set_member_preferences("mom", ui_profile="unknown_mode")


def test_agent_policy_role_boundary_and_sensitive_denylist(tmp_path: Path):
    store = HouseholdStore(tmp_path / "household.db")

    # Child cannot hold agent policy
    with pytest.raises(PermissionError):
        store.set_member_agent_policy("child", read_paths=[str(tmp_path)], allow_node_tasks=True)

    child = store.get_member("child")
    assert child is not None
    assert child.effective_agent_policy() == {
        "read_paths": [],
        "write_paths": [],
        "allow_node_tasks": False,
    }

    # Parent policy strips forbidden sensitive roots automatically
    safe_dir = tmp_path / "notes"
    safe_dir.mkdir()
    secret_dir = tmp_path / ".agent-bridge-secure"
    secret_dir.mkdir()
    dad = store.set_member_agent_policy(
        "dad",
        read_paths=[str(safe_dir), str(secret_dir), "/home/user/.ssh"],
        write_paths=[str(safe_dir)],
        allow_node_tasks=True,
    )
    assert dad is not None
    pol = dad.effective_agent_policy()
    assert pol["read_paths"] == [str(safe_dir.resolve())]
    assert pol["write_paths"] == [str(safe_dir.resolve())]

    # Constitutional denylist blocks machine.env and symlink escape even if parent root is tmp_path
    env_file = tmp_path / "machine.env"
    env_file.write_text("SECRET=123", encoding="utf-8")
    assert is_forbidden_sensitive_path(env_file.resolve())
    resolved, reason = validate_policy_path(str(env_file), [str(tmp_path)])
    assert resolved is None
    assert "敏感" in reason

    outside = tmp_path.parent / "outside_escape_test.txt"
    link = safe_dir / "escape_link"
    link.symlink_to(outside)
    resolved_esc, _ = validate_policy_path(str(link), [str(safe_dir)])
    assert resolved_esc is None


def test_parent_fs_read_write_and_node_tasks(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    readme = ws / "notes.md"
    readme.write_text("hello xiaoshu", encoding="utf-8")

    # Read file & dir inside whitelist
    res_file, st_file = parent_fs_read(str(readme), [str(ws)])
    assert st_file == "ok" and res_file["ok"] and res_file["content"] == "hello xiaoshu"

    res_dir, st_dir = parent_fs_read(str(ws), [str(ws)])
    assert st_dir == "ok" and res_dir["ok"] and res_dir["kind"] == "dir"

    # Write rejected when write_paths is empty
    res_no_w, st_no_w = parent_fs_write(str(ws / "out.txt"), "abc", [])
    assert st_no_w == "rejected" and not res_no_w["ok"]

    # Write allowed when write_paths contains ws
    out_file = ws / "sub" / "out.txt"
    res_w, st_w = parent_fs_write(str(out_file), "line1\n", [str(ws)], mode="overwrite")
    assert st_w == "ok" and res_w["ok"]
    res_a, st_a = parent_fs_write(str(out_file), "line2\n", [str(ws)], mode="append")
    assert st_a == "ok" and out_file.read_text(encoding="utf-8") == "line1\nline2\n"

    # Read-only Agent-Bridge node tasks query
    fake_db = _make_fake_ab_db(tmp_path / "ab_state.db")
    snap = query_node_tasks(fake_db, limit=5)
    assert snap["ok"] is True
    assert len(snap["active_sessions"]) == 1
    assert snap["active_sessions"][0]["runtime_id"] == "codex"
    assert snap["recent_plans"][0]["done_steps"] == 1
    assert snap["recent_plans"][0]["total_steps"] == 2
    assert snap["online_presence"][0]["node"] == "aio2"


def test_host_tool_executor_parent_vs_child_isolation(tmp_path: Path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "status.txt").write_text("all green", encoding="utf-8")
    fake_db = _make_fake_ab_db(tmp_path / "ab.db")

    async def _run():
        # Child never sees parent tools and direct calls are rejected
        child_exec = HostToolExecutor(
            ab=None,
            store=None,
            home_gateway=None,
            member_id="child",
            member_role="child",
            agent_policy={"read_paths": [str(ws)], "write_paths": [str(ws)], "allow_node_tasks": True},
            ab_db_path=fake_db,
        )
        child_names = {t["function"]["name"] for t in child_exec.available_tools()}
        assert "parent_node_tasks" not in child_names
        assert "parent_fs_read" not in child_names
        assert "parent_fs_write" not in child_names

        r1, s1 = await child_exec.execute("parent_node_tasks", {})
        assert not r1["ok"] and s1.status == "rejected"
        r2, s2 = await child_exec.execute("parent_fs_read", {"path": str(ws / "status.txt")})
        assert not r2["ok"] and s2.status == "rejected"
        r3, s3 = await child_exec.execute("parent_fs_write", {"path": str(ws / "x.txt"), "content": "nope"})
        assert not r3["ok"] and s3.status == "rejected"

        # Parent with read_paths + node_tasks (no write_paths) gets read + tasks, NOT write
        parent_exec = HostToolExecutor(
            ab=None,
            store=None,
            home_gateway=None,
            member_id="dad",
            member_role="parent",
            agent_policy={"read_paths": [str(ws)], "write_paths": [], "allow_node_tasks": True},
            ab_db_path=fake_db,
        )
        parent_names = {t["function"]["name"] for t in parent_exec.available_tools()}
        assert "parent_node_tasks" in parent_names
        assert "parent_fs_read" in parent_names
        assert "parent_fs_write" not in parent_names

        rt, st = await parent_exec.execute("parent_node_tasks", {"limit": 5})
        assert rt["ok"] and st.status == "ok" and len(rt["active_sessions"]) == 1
        rr, sr = await parent_exec.execute("parent_fs_read", {"path": str(ws / "status.txt")})
        assert rr["ok"] and sr.status == "ok" and rr["content"] == "all green"
        rw, sw = await parent_exec.execute("parent_fs_write", {"path": str(ws / "x.txt"), "content": "blocked"})
        assert not rw["ok"] and sw.status == "rejected"

    asyncio.run(_run())


def test_rest_endpoints_and_ui_elements(tmp_path: Path, monkeypatch):
    tmp_store = HouseholdStore(tmp_path / "api_household.db")
    monkeypatch.setattr(RUNTIME, "store", tmp_store)
    client = TestClient(app, headers=parent_headers())

    # Update UI profile via REST
    r_ui = client.post("/api/household/members/mom/ui_profile", json={"ui_profile": "hold_to_talk"})
    assert r_ui.status_code == 200
    assert r_ui.json()["member"]["ui_profile"] == "hold_to_talk"

    # Child cannot update agent_policy -> 403
    r_child_pol = client.post(
        "/api/household/members/child/agent_policy",
        json={"read_paths": [str(tmp_path)], "allow_node_tasks": True},
    )
    assert r_child_pol.status_code == 403

    # Dad can update agent_policy -> 200
    r_dad_pol = client.post(
        "/api/household/members/dad/agent_policy",
        json={"read_paths": [str(tmp_path)], "write_paths": [], "allow_node_tasks": True},
    )
    assert r_dad_pol.status_code == 200
    assert r_dad_pol.json()["agent_policy"]["read_paths"] == [str(tmp_path.resolve())]
    assert r_dad_pol.json()["agent_policy"]["write_paths"] == []

    # Child cannot read node_tasks -> 403
    r_child_tasks = client.get("/api/parent/node_tasks?member_id=child")
    assert r_child_tasks.status_code == 403

    # Frontend HTML smoke check
    html = Path("/Data/CascadeProjects/xiaoshu-companion/web/index.html").read_text(encoding="utf-8")
    for elem_id in (
        'id="stageMain"',
        'id="memberUiProfileSelect"',
        'id="voiceprintMemberSelect"',
        'id="holdTalkBtn"',
        'id="quickPhotoBtn"',
        'id="childQuickChips"',
        'id="parentWorkspaceBox"',
        'id="refreshNodeTasksBtn"',
        'id="policyReadPathsInput"',
        'id="policyWritePathsInput"',
        'id="saveAgentPolicyBtn"',
        'id="vpToast"',
    ):
        assert elem_id in html


def test_voiceprint_auto_switch_ui_profile_over_websocket(tmp_path: Path, monkeypatch):
    """Verify voiceprint identification persists toggle & emits member_updated with new ui_profile."""
    import base64
    from server.asr import TranscriptResult
    from server.router import RouteDecision
    from server.speaker_id import SpeakerMatchResult

    tmp_store = HouseholdStore(tmp_path / "vp_ws.db")
    tmp_store.add_voiceprint("mom", [1.0, 0.0, 0.0, 0.0])
    tmp_store.add_voiceprint("dad", [0.0, 1.0, 0.0, 0.0])
    monkeypatch.setattr(RUNTIME, "store", tmp_store)
    prev_vp_flag = RUNTIME.controls.voiceprint_enabled

    # 1. Verify _apply_parent_controls persists voiceprint_enabled in SQLite settings
    client = TestClient(app, headers=parent_headers())
    r = client.post("/api/parent/controls", json={"voiceprint_enabled": True})
    assert r.status_code == 200
    assert r.json()["controls"]["voiceprint_enabled"] is True
    assert tmp_store.get_setting("voiceprint_enabled") == "1"

    # Mock ASR, SpeakerID, Router, TTS for fast deterministic WS verification
    async def fake_transcribe(audio_bytes, mime_type="audio/wav"):
        return TranscriptResult(text="你好小树", language="zh", duration_s=1.5, elapsed_ms=10)

    match_queue = iter(
        [
            SpeakerMatchResult(True, "mom", 0.88, 0.12, "matched", elapsed_ms=8),
            SpeakerMatchResult(True, "dad", 0.91, 0.10, "matched", elapsed_ms=9),
        ]
    )

    async def fake_identify(audio_bytes, *, mime_type="audio/wav", enrolled):
        assert "mom" in enrolled and "dad" in enrolled
        return next(match_queue)

    async def fake_fast_route(*args, **kwargs):
        return RouteDecision(
            reply="收到啦！",
            need_cloud=False,
            emotion="happy",
            tier="fast_2b",
            elapsed_ms=5,
        )

    async def fake_synth(*args, **kwargs):
        return b"", 0

    monkeypatch.setattr(RUNTIME.asr, "transcribe", fake_transcribe)
    monkeypatch.setattr(RUNTIME.speaker_id, "identify", fake_identify)
    monkeypatch.setattr(RUNTIME.router, "fast_decide", fake_fast_route)
    monkeypatch.setattr(RUNTIME.tts, "synthesize", fake_synth)

    try:
        with client.websocket_connect("/ws/companion") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["controls"]["voiceprint_enabled"] is True

            # Start as child -> child_easy
            ws.send_json({"type": "hello", "member_id": "child"})
            hello_msg = ws.receive_json()
            assert hello_msg["active_member"]["member_id"] == "child"
            assert hello_msg["active_member"]["ui_profile"] == "child_easy"

            # Audio turn 1: voiceprint matches mom -> auto-switches to hold_to_talk
            ws.send_json(
                {
                    "type": "audio_turn",
                    "mime_type": "audio/wav",
                    "audio_b64": base64.b64encode(b"RIFFfakewav1").decode("ascii"),
                }
            )
            mom_switched = None
            while True:
                ev = ws.receive_json()
                if ev["type"] == "member_updated":
                    mom_switched = ev
                if ev["type"] == "turn_done":
                    break
            assert mom_switched is not None
            assert mom_switched["via"] == "voiceprint"
            assert mom_switched["active_member"]["member_id"] == "mom"
            assert mom_switched["active_member"]["ui_profile"] == "hold_to_talk"
            assert mom_switched["ui_profile"] == "hold_to_talk"

            # Audio turn 2: voiceprint matches dad -> auto-switches to parent_pro
            ws.send_json(
                {
                    "type": "audio_turn",
                    "mime_type": "audio/wav",
                    "audio_b64": base64.b64encode(b"RIFFfakewav2").decode("ascii"),
                }
            )
            dad_switched = None
            while True:
                ev = ws.receive_json()
                if ev["type"] == "member_updated":
                    dad_switched = ev
                if ev["type"] == "turn_done":
                    break
            assert dad_switched is not None
            assert dad_switched["via"] == "voiceprint"
            assert dad_switched["active_member"]["member_id"] == "dad"
            assert dad_switched["active_member"]["ui_profile"] == "parent_pro"
            assert dad_switched["ui_profile"] == "parent_pro"
    finally:
        RUNTIME.controls.voiceprint_enabled = prev_vp_flag


def test_speaker_silence_trim_and_calibrated_child_threshold():
    import numpy as np
    from server.config import SETTINGS
    from server.speaker_id import match_embedding, trim_leading_trailing_silence

    # 1. Leading/trailing silence trimming keeps active speech + padding
    sr = 16000
    silence = np.zeros(sr * 2, dtype=np.float32)
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    padded = np.concatenate([silence, speech, silence])
    trimmed = trim_leading_trailing_silence(padded, sample_rate=sr)
    assert sr * 0.9 <= trimmed.size <= sr * 1.4

    # 2. Calibrated threshold (0.52) accepts genuine child match (~0.56-0.61 vs 0.24)
    #    while still rejecting inter-member noise (~0.27) and stranger (~0.08).
    assert SETTINGS.speaker_threshold == pytest.approx(0.52)
    enrolled = {
        "child": [[1.0, 0.0, 0.0, 0.0]],
        "mom": [[0.0, 1.0, 0.0, 0.0]],
    }
    child_probe = np.array([0.58, 0.23, 0.78, 0.0], dtype=np.float32)
    res_ok = match_embedding(child_probe, enrolled)
    assert res_ok.matched is True
    assert res_ok.member_id == "child"

    noise_probe = np.array([0.27, 0.20, 0.94, 0.0], dtype=np.float32)
    res_low = match_embedding(noise_probe, enrolled)
    assert res_low.matched is False
    assert res_low.reason == "low_confidence"
    assert res_low.candidate_id == "child"


def test_index_html_cache_busting_headers():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "no-cache" in resp.headers.get("cache-control", "")
    assert "/static/app.js?v=" in resp.text
    assert "/static/styles.css?v=" in resp.text


