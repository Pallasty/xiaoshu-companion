"""Tests for Cedric/爸爸-only Advanced Config gate, 6-digit passcode / voiceprint unlock, and desktop Agent permissions."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from server.app import (
    RUNTIME,
    _effective_cli_params_for_member,
    _is_admin_member,
    app,
)
from server.household_store import HouseholdStore
from server.router import build_codex_exec_command, build_cursor_cli_command


def test_is_admin_member_strictly_cedric_and_dad():
    assert _is_admin_member("dad", "爸爸", "parent") is True
    assert _is_admin_member("m_170ab32", "Cedric", "parent") is True
    assert _is_admin_member("custom_id", "Cedric", "parent") is True
    # Non-admin roles / names must be rejected
    assert _is_admin_member("mom", "妈妈", "parent") is False
    assert _is_admin_member("child", "小朋友", "child") is False
    assert _is_admin_member("m_gengxi", "庚熹", "child") is False
    assert _is_admin_member("guest", "访客", "guest") is False
    # Even if someone named a child "Cedric", non-parent role is rejected
    assert _is_admin_member("m_fake", "Cedric", "child") is False


def test_elevated_cli_command_builders(tmp_path: Path):
    out_file = tmp_path / "out.txt"
    ws = tmp_path / "repo"
    ws.mkdir()

    # Default read-only Codex
    cmd_ro = build_codex_exec_command(out_file)
    assert "--sandbox" in cmd_ro and cmd_ro[cmd_ro.index("--sandbox") + 1] == "read-only"
    assert "--approve-for-me" not in cmd_ro
    assert "--trust" not in cmd_ro

    # Elevated workspace-write + MCP + workspace dir
    # Codex CLI: --approve-for-me implies workspace-write and is mutually exclusive with --sandbox.
    cmd_rw = build_codex_exec_command(
        out_file,
        sandbox_mode="workspace-write",
        trust_mcp=True,
        workspace_dir=str(ws),
    )
    assert "--sandbox" not in cmd_rw
    assert "--approve-for-me" in cmd_rw
    assert "--trust" in cmd_rw
    assert "-C" in cmd_rw and cmd_rw[cmd_rw.index("-C") + 1] == str(ws)

    # Elevated danger-full-access uses --sandbox danger-full-access without --approve-for-me
    cmd_full = build_codex_exec_command(out_file, sandbox_mode="danger-full-access")
    assert cmd_full[cmd_full.index("--sandbox") + 1] == "danger-full-access"
    assert "--approve-for-me" not in cmd_full

    # Default read-only Cursor CLI
    cur_ro = build_cursor_cli_command("hello")
    assert "--mode" in cur_ro and cur_ro[cur_ro.index("--mode") + 1] == "ask"
    assert "--approve-mcps" not in cur_ro
    assert "--auto-review" not in cur_ro

    # Elevated Cursor CLI agent_safe + MCP + workspace
    cur_safe = build_cursor_cli_command(
        "check git status",
        mode="agent_safe",
        approve_mcps=True,
        workspace_dir=str(ws),
    )
    assert "--mode" not in cur_safe
    assert "--auto-review" in cur_safe
    assert "--approve-mcps" in cur_safe
    assert "--workspace" in cur_safe and cur_safe[cur_safe.index("--workspace") + 1] == str(ws)

    # Elevated Cursor CLI agent_force
    cur_force = build_cursor_cli_command("run pytest", mode="agent_force")
    assert "--mode" not in cur_force
    assert "--force" in cur_force


def test_advanced_passcode_unlock_and_control_enforcement(tmp_path: Path):
    prev_store = RUNTIME.store
    prev_tokens = dict(RUNTIME.advanced_tokens)
    prev_sandbox = RUNTIME.controls.codex_sandbox_mode
    prev_trust = RUNTIME.controls.codex_trust_mcp
    prev_cursor_exec = RUNTIME.controls.cursor_exec_mode
    prev_cursor_mcp = RUNTIME.controls.cursor_approve_mcps
    prev_vision = RUNTIME.controls.vision_cloud_consent
    try:
        RUNTIME.store = HouseholdStore(tmp_path / "household.db")
        RUNTIME.advanced_tokens.clear()
        RUNTIME.controls.codex_sandbox_mode = "read-only"
        RUNTIME.controls.codex_trust_mcp = False
        RUNTIME.controls.cursor_exec_mode = "ask"
        RUNTIME.controls.cursor_approve_mcps = False
        RUNTIME.controls.vision_cloud_consent = False

        client = TestClient(app)

        # 1) Status: dad is admin, mom/child are not
        assert client.get("/api/parent/advanced/status?member_id=dad").json()["is_admin"] is True
        assert client.get("/api/parent/advanced/status?member_id=mom").json()["is_admin"] is False
        assert client.get("/api/parent/advanced/status?member_id=child").json()["is_admin"] is False

        # 2) Elevated CLI controls rejected without unlock token
        r_denied = client.post("/api/parent/controls", json={"codex_sandbox_mode": "workspace-write"})
        assert r_denied.status_code == 403
        assert r_denied.json()["error"] == "advanced_unlock_required"
        assert RUNTIME.controls.codex_sandbox_mode == "read-only"

        # 3) Non-admin cannot set passcode
        r_non_admin = client.post(
            "/api/parent/advanced/setup_passcode",
            json={"member_id": "mom", "passcode": "654321"},
        )
        assert r_non_admin.status_code == 403

        # 4) Invalid passcode format rejected
        r_bad = client.post(
            "/api/parent/advanced/setup_passcode",
            json={"member_id": "dad", "passcode": "1234"},
        )
        assert r_bad.status_code == 400

        # 5) Admin sets 6-digit passcode and receives token
        r_setup = client.post(
            "/api/parent/advanced/setup_passcode",
            json={"member_id": "dad", "passcode": "654321"},
        )
        assert r_setup.status_code == 200
        tok = r_setup.json()["advanced_token"]
        assert tok

        # 6) With token, elevated CLI & MCP switches succeed
        r_ok = client.post(
            "/api/parent/controls",
            headers={"X-Advanced-Token": tok},
            json={
                "codex_sandbox_mode": "workspace-write",
                "codex_trust_mcp": True,
                "cursor_exec_mode": "agent_safe",
                "cursor_approve_mcps": True,
                "vision_cloud_consent": True,
            },
        )
        assert r_ok.status_code == 200
        assert RUNTIME.controls.codex_sandbox_mode == "workspace-write"
        assert RUNTIME.controls.codex_trust_mcp is True
        assert RUNTIME.controls.cursor_exec_mode == "agent_safe"
        assert RUNTIME.controls.cursor_approve_mcps is True

        # 7) Runtime member isolation: child/mom ALWAYS downgraded to read-only + no MCP!
        cp_child, audit_child = _effective_cli_params_for_member("child", "小朋友", "child")
        assert cp_child["codex_sandbox_mode"] == "read-only"
        assert cp_child["codex_trust_mcp"] is False
        assert cp_child["cursor_exec_mode"] == "ask"
        assert cp_child["cursor_approve_mcps"] is False
        assert audit_child == ""

        cp_dad, audit_dad = _effective_cli_params_for_member("dad", "爸爸", "parent")
        assert cp_dad["codex_sandbox_mode"] == "workspace-write"
        assert cp_dad["codex_trust_mcp"] is True
        assert "Codex工作区可写" in audit_dad

        # 8) Lock immediately revokes token; subsequent risky updates blocked with 403
        client.post("/api/parent/advanced/lock", json={"advanced_token": tok})
        r_after_lock = client.post(
            "/api/parent/controls",
            headers={"X-Advanced-Token": tok},
            json={"vision_cloud_consent": False},
        )
        assert r_after_lock.status_code == 403

        # 9) Wrong passcode fails; correct passcode unlocks again
        assert client.post(
            "/api/parent/advanced/unlock",
            json={"member_id": "dad", "method": "passcode", "passcode": "000000"},
        ).status_code == 403
        r_unlock = client.post(
            "/api/parent/advanced/unlock",
            json={"member_id": "dad", "method": "passcode", "passcode": "654321"},
        )
        assert r_unlock.status_code == 200
        assert r_unlock.json()["verified_via"] == "passcode"
    finally:
        RUNTIME.store = prev_store
        RUNTIME.advanced_tokens = prev_tokens
        RUNTIME.controls.codex_sandbox_mode = prev_sandbox
        RUNTIME.controls.codex_trust_mcp = prev_trust
        RUNTIME.controls.cursor_exec_mode = prev_cursor_exec
        RUNTIME.controls.cursor_approve_mcps = prev_cursor_mcp
        RUNTIME.controls.vision_cloud_consent = prev_vision


def test_advanced_voiceprint_unlock_admin_only(tmp_path: Path, monkeypatch):
    prev_store = RUNTIME.store
    prev_tokens = dict(RUNTIME.advanced_tokens)
    try:
        RUNTIME.store = HouseholdStore(tmp_path / "household.db")
        RUNTIME.advanced_tokens.clear()
        RUNTIME.store.add_voiceprint("dad", [0.5, 0.5, 0.5, 0.5])
        RUNTIME.store.add_voiceprint("mom", [0.1, 0.9, 0.1, 0.1])

        client = TestClient(app)
        fake_b64 = base64.b64encode(b"RIFF0000WAVE").decode("ascii")

        # Voice matches mom (non-admin) -> rejected even when requesting as dad
        async def _fake_identify_mom(audio_bytes, mime_type, enrolled):
            return SimpleNamespace(matched=True, member_id="mom", score=0.88)

        monkeypatch.setattr(RUNTIME.speaker_id, "identify", _fake_identify_mom)
        r_mom = client.post(
            "/api/parent/advanced/unlock",
            json={"member_id": "dad", "method": "voiceprint", "audio_b64": fake_b64, "mime_type": "audio/wav"},
        )
        assert r_mom.status_code == 403
        assert r_mom.json()["error"] == "voiceprint_mismatch"

        # Voice matches dad (admin) -> unlocked!
        async def _fake_identify_dad(audio_bytes, mime_type, enrolled):
            return SimpleNamespace(matched=True, member_id="dad", score=0.91)

        monkeypatch.setattr(RUNTIME.speaker_id, "identify", _fake_identify_dad)
        r_dad = client.post(
            "/api/parent/advanced/unlock",
            json={"member_id": "dad", "method": "voiceprint", "audio_b64": fake_b64, "mime_type": "audio/wav"},
        )
        assert r_dad.status_code == 200
        data = r_dad.json()
        assert data["ok"] is True
        assert data["verified_via"] == "voiceprint"
        assert data["advanced_token"]
    finally:
        RUNTIME.store = prev_store
        RUNTIME.advanced_tokens = prev_tokens
