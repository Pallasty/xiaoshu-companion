"""Tests for per-member TTS voice + embodied avatar persistence and sync."""

from __future__ import annotations

from conftest import parent_headers
import base64
import sqlite3
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.household_store import HouseholdStore
from server.tts import AVAILABLE_VOICES


def _columns(db_path) -> set[str]:
    with sqlite3.connect(str(db_path)) as conn:
        return {row[1] for row in conn.execute("PRAGMA table_info(members)").fetchall()}


def test_sqlite_migration_is_idempotent_and_persists_across_reload(tmp_path):
    db = tmp_path / "household.db"
    # Simulate a pre-feature database: members table without tts_voice / avatar_id, with legacy voice_pref.
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            """
            CREATE TABLE members (
                member_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL,
                avatar_emoji TEXT NOT NULL DEFAULT '🌱',
                memory_scope TEXT NOT NULL,
                voice_pref TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO members VALUES ('child', '小朋友', 'child', '🌱', 'family:member:child', '', 1, 1)"
        )
        conn.execute(
            "INSERT INTO members VALUES ('dad', '爸爸', 'parent', '👨', 'family:member:dad', 'zm_yunxi', 2, 2)"
        )

    store = HouseholdStore(db)
    cols = _columns(db)
    assert "tts_voice" in cols and "avatar_id" in cols
    assert store.get_member("child").display_name == "小朋友"
    assert store.get_member("dad").tts_voice == "zm_yunxi"  # legacy voice_pref carried over

    store.set_member_preferences("child", tts_voice="zf_xiaobei", avatar_id="starcat")
    store.set_member_preferences("dad", avatar_id="owl")

    # Reload (and re-run migration) — preferences survive and columns are not duplicated.
    reloaded = HouseholdStore(db)
    HouseholdStore(db)
    assert _columns(db) == cols
    child = reloaded.get_member("child")
    dad = reloaded.get_member("dad")
    assert (child.tts_voice, child.avatar_id) == ("zf_xiaobei", "starcat")
    assert (dad.tts_voice, dad.avatar_id) == ("zm_yunxi", "owl")
    assert child.to_dict()["avatar_id"] == "starcat"

    # Updating a profile (name/role) must not wipe the saved voice/avatar.
    reloaded.upsert_member("child", "小明", "child", "🌱")
    child2 = reloaded.get_member("child")
    assert (child2.display_name, child2.tts_voice, child2.avatar_id) == ("小明", "zf_xiaobei", "starcat")


def _drain_until(ws, stop_types, limit=40):
    events = []
    for _ in range(limit):
        ev = ws.receive_json()
        events.append(ev)
        if ev.get("type") in stop_types:
            break
    return events


def test_member_voice_avatar_persist_switch_and_voiceprint_sync(tmp_path):
    from server.asr import TranscriptResult
    from server.speaker_id import SpeakerMatchResult

    store = HouseholdStore(tmp_path / "household.db")
    store.add_voiceprint("mom", [0.0, 1.0, 0.0])
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    voices_used: list[str | None] = []

    async def fake_synth(text, voice=None, speed=None):
        voices_used.append(voice)
        return fake_wav, 10

    prev_vp = RUNTIME.controls.voiceprint_enabled
    RUNTIME.controls.voiceprint_enabled = True
    try:
        with (
            patch.object(RUNTIME, "store", store),
            patch.object(RUNTIME.tts, "synthesize", side_effect=fake_synth),
            patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        ):
            client = TestClient(app, headers=parent_headers())
            with client.websocket_connect("/ws/companion") as ws:
                ready = ws.receive_json()
                assert ready["type"] == "ready"
                assert {"xiaoshu", "sunflower", "starcat", "owl"} <= {a["id"] for a in ready["avatars"]}
                assert ready["avatar_id"] == "xiaoshu"

                # Refresh restore: Pad hello carries its stored member; server confirms that member's prefs.
                ws.send_json({"type": "hello", "device_name": "pad", "member_id": "child"})
                prefs = ws.receive_json()
                assert prefs["type"] == "member_prefs"
                assert prefs["active_member"]["member_id"] == "child"

                # 1. Voice + avatar change persists to the active member (child).
                alt_voice = next(v for v in AVAILABLE_VOICES if v != ready["voice"])
                ws.send_json({"type": "set_voice", "voice": alt_voice})
                vu = ws.receive_json()
                assert vu["type"] == "voice_updated" and vu["member_id"] == "child"
                ws.send_json({"type": "set_avatar", "avatar_id": "sunflower"})
                au = ws.receive_json()
                assert au["type"] == "avatar_updated" and au["avatar_id"] == "sunflower"
                child = HouseholdStore(tmp_path / "household.db").get_member("child")
                assert (child.tts_voice, child.avatar_id) == (alt_voice, "sunflower")

                # Invalid values are ignored and never persisted.
                ws.send_json({"type": "set_voice", "voice": "not_a_voice"})
                ws.send_json({"type": "set_avatar", "avatar_id": "dragon"})
                ws.send_json({"type": "ping"})
                assert ws.receive_json()["type"] == "pong"
                assert store.get_member("child").tts_voice == alt_voice
                assert store.get_member("child").avatar_id == "sunflower"

                # 2. Manual switch to dad: dad has no saved prefs -> default voice + default avatar.
                store.set_member_preferences("mom", tts_voice="zm_yunxia", avatar_id="owl")
                ws.send_json({"type": "set_member", "member_id": "dad"})
                mu = ws.receive_json()
                assert mu["type"] == "member_updated" and mu["via"] == "manual"
                assert mu["active_member"]["member_id"] == "dad"
                assert mu["avatar_id"] == "xiaoshu"
                assert mu["tts_voice"] == mu["active_member"]["tts_voice"]
                assert mu["tts_voice"] != alt_voice  # child's voice must not leak to dad

                # dad picks a voice; switching back to child restores child's saved voice + avatar.
                ws.send_json({"type": "set_voice", "voice": "zm_yunjian"})
                assert ws.receive_json()["member_id"] == "dad"
                ws.send_json({"type": "set_member", "member_id": "child"})
                mu = ws.receive_json()
                assert (mu["tts_voice"], mu["avatar_id"]) == (alt_voice, "sunflower")
                assert store.get_member("dad").tts_voice == "zm_yunjian"

            # 3. Refresh: new connection + hello with stored member restores saved prefs.
            with client.websocket_connect("/ws/companion") as ws:
                ws.receive_json()
                ws.send_json({"type": "hello", "member_id": "dad"})
                mu = ws.receive_json()
                assert mu["type"] == "member_updated" and mu["via"] == "hello"
                assert mu["tts_voice"] == "zm_yunjian"

            # 4. Voiceprint auto-switch child -> mom syncs mom's voice + avatar, and mom's reply uses her voice.
            with (
                patch.object(
                    RUNTIME.asr,
                    "transcribe",
                    AsyncMock(return_value=TranscriptResult(text="你好小树", language="zh", duration_s=1.2, elapsed_ms=20)),
                ),
                patch.object(
                    RUNTIME.speaker_id,
                    "identify",
                    AsyncMock(return_value=SpeakerMatchResult(True, "mom", 0.91, 0.2, "matched", 15)),
                ),
            ):
                with client.websocket_connect("/ws/companion") as ws:
                    ws.receive_json()
                    ws.send_json({"type": "hello", "member_id": "child"})
                    ws.receive_json()
                    voices_used.clear()
                    ws.send_json({
                        "type": "audio_turn",
                        "mime_type": "audio/wav",
                        "audio_b64": base64.b64encode(fake_wav).decode("ascii"),
                    })
                    events = _drain_until(ws, {"turn_done"})
                    vp = [e for e in events if e["type"] == "member_updated" and e.get("via") == "voiceprint"]
                    assert vp, [e["type"] for e in events]
                    assert vp[0]["active_member"]["member_id"] == "mom"
                    assert (vp[0]["tts_voice"], vp[0]["avatar_id"]) == ("zm_yunxia", "owl")
                    assert voices_used and all(v == "zm_yunxia" for v in voices_used)
    finally:
        RUNTIME.controls.voiceprint_enabled = prev_vp
