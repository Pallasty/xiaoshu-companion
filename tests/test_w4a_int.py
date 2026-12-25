"""Integration tests for Wave 4A (`W4A-INT`) LR-ASD active speaker wiring in server.app."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from server import app as app_mod
from server.active_speaker import (
    CallableActiveSpeakerScorer,
    FaceTrackCandidate,
    LivingRoomSpeakerResolver,
    allows_t1_speaker_hint,
    grants_admin_or_l2,
    grants_personal_memory_lock,
)


def _voiced_audio(seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(seconds * 16000)), dtype=np.float32) / 16000.0
    return (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def _gray_frames(n: int, value: float) -> list[np.ndarray]:
    return [np.full((112, 112), value, dtype=np.float32) for _ in range(n)]


def test_runtime_wires_active_speaker_with_t1_hard_ceiling() -> None:
    st = app_mod.RUNTIME.active_speaker.status()
    assert st["t1_hint_only"] is True
    assert st["grants_personal_memory"] is False
    assert st["grants_admin_or_l2"] is False
    assert "backend" in st
    assert "latency_ms" in st


def test_parent_status_and_household_skills_expose_active_speaker_readonly() -> None:
    client = TestClient(app_mod.app)
    tok, _ = app_mod.RUNTIME.issue_advanced_token("parent")
    headers = {"X-Advanced-Token": tok}

    r_parent = client.get("/api/parent/status", headers=headers)
    assert r_parent.status_code == 200
    body_parent = r_parent.json()
    assert "active_speaker" in body_parent
    assert body_parent["active_speaker"]["t1_hint_only"] is True
    assert body_parent["active_speaker"]["grants_personal_memory"] is False
    assert body_parent["active_speaker"]["grants_admin_or_l2"] is False

    r_skills = client.get("/api/household/skills", headers=headers)
    assert r_skills.status_code == 200
    body_skills = r_skills.json()
    assert "active_speaker" in body_skills
    assert body_skills["active_speaker"]["grants_personal_memory"] is False
    assert body_skills["active_speaker"]["grants_admin_or_l2"] is False


def test_active_speaker_hint_never_unlocks_locked_or_public_session() -> None:
    scorer = CallableActiveSpeakerScorer(
        lambda _a, v: np.full((v.shape[0],), float(np.mean(v)) / 100.0 - 1.0, dtype=np.float32)
    )
    resolver = LivingRoomSpeakerResolver(scorer=scorer, active_threshold=0.2)

    session = app_mod.SessionRecord(
        session_id="w4a-test-session",
        device_name="living-room-pad",
        member_id="child",
        member_name="小宝",
        member_role="child",
    )
    assert session.authorized() is False

    dec = resolver.resolve(
        _voiced_audio(),
        [
            FaceTrackCandidate(
                track_id="spoof_parent",
                frames=_gray_frames(10, 240.0),
                member_id="parent",
                liveness_passed=False,
            ),
            FaceTrackCandidate(
                track_id="live_child",
                frames=_gray_frames(10, 190.0),
                member_id="child",
                liveness_passed=True,
                voiceprint_similarity=0.90,
            ),
        ],
    )
    assert allows_t1_speaker_hint(dec) is True
    assert dec.suggested_member_id == "child"
    assert grants_personal_memory_lock(dec) is False
    assert grants_admin_or_l2(dec) is False
    # Session remains strictly locked; T1 hint NEVER elevates authority
    assert session.authorized() is False
    assert session.private_member == ""
