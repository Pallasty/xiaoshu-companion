"""Synthetic members only. No camera, remote inference or production key."""
from __future__ import annotations

import base64
import sqlite3
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from fastapi.testclient import TestClient

from server import app as api
from server.ab_bridge import AbStatus
from server.household_store import HouseholdStore
from server.identity import FaceVault, IdentityError, Observation, centroid, decide

PIN = "123456"


def samples(axis: int) -> list[np.ndarray]:
    basis = np.eye(128, dtype="<f4")
    return [v / np.linalg.norm(v) for v in (basis[axis] + .05 * basis[k] for k in range(10, 13))]


@pytest.fixture
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FaceVault:
    monkeypatch.setenv("HOME", str(tmp_path))
    store = HouseholdStore(tmp_path / "household.db")
    monkeypatch.setattr(api.RUNTIME, "store", store)
    monkeypatch.setattr(api.RUNTIME.controls, "family_daily_mode", False)
    monkeypatch.setattr(api.RUNTIME, "member_attempts", deque())
    monkeypatch.setattr(api.RUNTIME, "advanced_tokens", {})
    return FaceVault(store)


def test_restart_key_and_authenticated_record(vault: FaceVault) -> None:
    vault.enroll("child", samples(1))
    key = vault.keys / "sface-v1.key"
    assert key.stat().st_mode & 0o777 == 0o600
    assert vault.keys.stat().st_mode & 0o777 == 0o700
    cold = FaceVault(HouseholdStore(vault.path))
    assert set(cold.observe([samples(1)[0]], "dad").matches) == {"child"}
    with closing(sqlite3.connect(vault.path)) as db, db:
        sealed, = db.execute("SELECT sealed FROM face_templates").fetchone()
        assert centroid(samples(1)).tobytes() not in sealed
        db.execute("UPDATE face_templates SET revision='moved'")
    with pytest.raises(InvalidTag):
        cold.observe([samples(1)[0]], "child")
    key.chmod(0o644)
    with pytest.raises(IdentityError):
        cold.observe([samples(1)[0]], "child")
    key.unlink()
    with pytest.raises(FileNotFoundError):
        cold.enroll("dad", samples(2))
    assert not key.exists()
    cold.forget("child")
    assert not cold.observe([samples(1)[0]], "child").matches


def test_enrollment_quality_and_delete(vault: FaceVault) -> None:
    a, b, c = samples(1)
    for bad in ([a], [a, a, a], [a, b, samples(2)[0]], [a, b, c * np.nan], [a, b, c[:32]]):
        with pytest.raises(IdentityError):
            vault.enroll("child", bad)
    with pytest.raises(IdentityError):
        vault.enroll("missing", samples(1))
    api.RUNTIME.store.upsert_member("sample", "示例", "child", "")
    vault.enroll("sample", samples(1))
    with pytest.raises(IdentityError):
        vault.enroll("sample", samples(2))
    with pytest.raises(IdentityError):
        vault.enroll("dad", samples(1))
    assert api.RUNTIME.store.delete_member("sample")[0]
    assert not vault.observe([a], "child").matches


def test_joint_decision_and_revocation(vault: FaceVault) -> None:
    vault.enroll("child", samples(1))
    vault.enroll("dad", samples(2))
    a, b = samples(1)[0], samples(2)[0]
    match = vault.observe([a], "child")
    group = vault.observe([a, b], "child")
    assert not decide("child", "child", match, vault, voice_attempted=True).lock
    assert decide("child", "dad", group, vault, voice_attempted=True).member == "dad"
    assert decide("child", "child", group, vault, voice_attempted=True).lock
    for observed, voice in ((match, None), (match, "dad"), (vault.observe([a, a], "child"), "child"),
                            (vault.observe([a, samples(3)[0]], "child"), "child"),
                            (vault.observe([(a+b)/np.linalg.norm(a+b)], "child"), "child"),
                            (Observation(match.matches, "dad"), "child"),
                            (Observation(match.matches, "child", time.monotonic()-21), "child")):
        result = decide("child", voice, observed, vault, voice_attempted=True)
        assert result.lock and result.member is None
    vault.forget("child")
    vault.enroll("child", samples(1))
    assert decide("child", "child", match, vault, voice_attempted=True).member is None


@pytest.fixture
def client(vault: FaceVault, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    runtime = api.RUNTIME
    runtime.store.set_setting("advanced_passcode_hash", api._hash_advanced_passcode(PIN))
    monkeypatch.setattr(runtime.ab, "get_status", AsyncMock(return_value=AbStatus(True, "测试")))
    monkeypatch.setattr(runtime.router, "check_fast_llm_health", AsyncMock(return_value=True))
    return TestClient(api.app)


def request(ws: Any, action: str, **options: Any) -> dict[str, Any]:
    frames = [{"b64": base64.b64encode(bytes([i])).decode()} for i in range(3 if action == "enroll" else 1)]
    ws.send_json({"type": "identity", "action": action, "consent": True, "frames": frames,
                  "member_id": "child", **options})
    event = ws.receive_json()
    if event["type"] == "personal_access":
        assert not event["enabled"]
        event = ws.receive_json()
    assert event["type"] == "identity_result"
    return event


def unlock(ws: Any) -> str:
    ws.send_json({"type": "unlock_member", "passcode": PIN, "member_id": "child"})
    return ws.receive_json()["history_token"]


def test_consent_and_fresh_pin(client: TestClient, vault: FaceVault, monkeypatch: pytest.MonkeyPatch) -> None:
    extractor = Mock(side_effect=[[v] for v in samples(1)])
    monkeypatch.setattr(api, "extract_vectors", extractor)
    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()
        assert not request(ws, "enroll", passcode=PIN)["ok"]
        assert unlock(ws)
        for options in ({"consent": False, "passcode": PIN}, {"member_id": "dad", "passcode": PIN},
                        {"passcode": "000000"}, {}):
            assert not request(ws, "enroll", **options)["ok"]
        extractor.assert_not_called()
        assert request(ws, "enroll", passcode=PIN)["ok"]
        assert vault.observe(samples(1)[:1], "child").matches
        assert not request(ws, "forget")["ok"]
        assert request(ws, "forget", passcode=PIN)["ok"]
        assert not vault.observe(samples(1)[:1], "child").matches


@pytest.mark.parametrize("faces,voice,expected", [([1], "dad", None), ([2], "dad", "dad"),
                                                   ([1, 2], "dad", "dad"), ([3], "child", None)])
def test_speaker_isolation(client: TestClient, vault: FaceVault, monkeypatch: pytest.MonkeyPatch,
                           faces: list[int], voice: str, expected: str | None) -> None:
    runtime = api.RUNTIME
    for axis, member in enumerate(("child", "dad"), start=1):
        vault.enroll(member, samples(axis))
        runtime.store.add_voiceprint(member, [0.1, 0.2])
    monkeypatch.setattr(runtime.controls, "voiceprint_enabled", True)
    monkeypatch.setattr(api, "extract_vectors", lambda frame: [samples(i)[0] for i in faces])
    monkeypatch.setattr(runtime.asr, "transcribe", AsyncMock(return_value=SimpleNamespace(
        text="我喜欢什么", elapsed_ms=1, duration_s=1.0)))
    monkeypatch.setattr(runtime.speaker_id, "identify", AsyncMock(return_value=SimpleNamespace(
        member_id=voice, matched=True)))
    monkeypatch.setattr(api, "_stream_tts_reply", AsyncMock())
    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()
        headers = {"X-Member-Token": unlock(ws)}
        path = "/api/household/history?member_id=child"
        assert client.get(path, headers=headers).status_code == 200
        assert client.get(path.replace("child", "dad"), headers=headers).status_code == 403
        request(ws, "probe")
        ws.send_json({"type": "audio_turn", "audio_b64": "YQ=="})
        events = []
        while not events or events[-1]["type"] != "turn_done":
            events.append(ws.receive_json())
        switched = [e["active_member"]["member_id"] for e in events if e["type"] == "member_updated"]
        assert switched == ([expected] if expected else [])
        assert any(e.get("decision") == "member_locked" for e in events)
        assert client.get(path, headers=headers).status_code == 403
        session = next(iter(runtime.sessions.values()))
        assert not session.history and not session.authorized() and session.observation is None


def test_pin_rotation_and_shared_failure_limit(client: TestClient) -> None:
    path = "/api/parent/advanced/"
    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()
        old = unlock(ws)
        admin = client.post(path+"unlock", json={"member_id": "dad", "passcode": PIN}).json()["advanced_token"]
        assert client.post(path+"setup_passcode", json={"member_id": "dad", "passcode": "789012",
                                                       "current_passcode": PIN}).status_code == 200
        assert not api.RUNTIME.verify_advanced_token(admin)
        assert client.get("/api/household/history?member_id=child", headers={"X-Member-Token": old}).status_code == 403
        for _ in range(5):
            assert not unlock(ws)
        assert client.post(path+"unlock", json={"member_id": "dad", "passcode": "789012"}).status_code == 403


def test_history_totals_and_sensitive_actions(client: TestClient) -> None:
    for member in ("child", "dad", "dad"):
        api.RUNTIME.store.record_turn(member_id=member, session_id="test", device_name="pad",
                                      user_text=member, assistant_text="ok", route="local")
    with client.websocket_connect("/ws/companion") as ws:
        assert "home_location" not in ws.receive_json()
        headers = {"X-Member-Token": unlock(ws)}
        path = "/api/household/history?member_id=child"
        data = client.get(path, headers=headers).json()
        assert data["history_stats"]["per_member_counts"] == {"child": 1}
        assert data["history_stats"]["total_turns"] == 1
        assert "session_id" not in data["turns"][0] and "device_name" not in data["turns"][0]
        for endpoint in ("home/action", "home/onkyo/control", "parent/location", "parent/controls"):
            assert client.post("/api/"+endpoint, headers=headers, json={}).status_code == 403
        admin = {"X-Advanced-Token": api.RUNTIME.issue_advanced_token("dad")[0]}
        assert client.get(path, headers=admin).json()["history_stats"]["total_turns"] == 3


def test_personal_grant_cannot_elevate_cli_or_enroll_voice_without_consent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api.RUNTIME.controls, "voiceprint_enabled", True)
    admin = {"X-Advanced-Token": api.RUNTIME.issue_advanced_token("dad")[0]}
    assert client.post("/api/household/voiceprints/enroll", headers=admin,
                       json={"member_id": "dad", "audio_b64": "YQ=="}).status_code == 403
    settings, badge = api._effective_cli_params_for_member("dad", "爸爸", "parent", elevated=False)
    assert not badge and settings["codex_sandbox_mode"] == "read-only"
    assert not settings["codex_trust_mcp"] and not settings["cursor_approve_mcps"]
    assert settings["cursor_exec_mode"] in ("ask", "plan")
