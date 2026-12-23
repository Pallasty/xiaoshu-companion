"""Tests for TTS engine mode routing (Kokoro / Dual-Story / OmniVoice) and fallback."""

from __future__ import annotations

import asyncio

from server.app import RUNTIME, _apply_parent_controls, _resolve_tts_engine_for_turn
from server.tts import LocalMandarinTtsEngine


def test_resolve_tts_engine_for_turn() -> None:
    short_chat = "今天天气真不错，记得多喝水哦！"
    long_story = (
        "从前在一片安静的森林里，住着一只怕黑的小萤火虫。"
        "每天晚上天一黑，它就躲在树叶底下发抖，直到有一天，迷路的小蚂蚁找到了它，"
        "它鼓起勇气点亮了小灯笼，照亮了大家回家的路。"
    )
    assert _resolve_tts_engine_for_turn("kokoro", long_story) == "kokoro"
    assert _resolve_tts_engine_for_turn("omnivoice", short_chat) == "omnivoice"
    assert _resolve_tts_engine_for_turn("dual_story", short_chat) == "kokoro"
    assert _resolve_tts_engine_for_turn("dual_story", long_story) == "omnivoice"


def test_omnivoice_falls_back_to_kokoro_on_error(monkeypatch) -> None:
    engine = LocalMandarinTtsEngine()

    def fake_omni(_text: str):
        raise ConnectionRefusedError("omnivoice offline")

    def fake_kokoro(text: str, voice=None, speed=None):
        return b"RIFF_FALLBACK_" + text.encode("utf-8"), 12

    monkeypatch.setattr(engine, "_synthesize_omnivoice_sync", fake_omni)
    monkeypatch.setattr(engine, "_synthesize_sync", fake_kokoro)

    wav, ms = asyncio.run(engine.synthesize("你好小树", engine="omnivoice"))
    assert wav.startswith(b"RIFF_FALLBACK_")
    assert ms == 12


def test_tts_engine_mode_control_persistence() -> None:
    prev = RUNTIME.controls.tts_engine_mode
    try:
        tok, _ = RUNTIME.issue_advanced_token("dad")
        controls, err = _apply_parent_controls({"tts_engine_mode": "dual_story"}, advanced_token=tok)
        assert err is None
        assert controls["tts_engine_mode"] == "dual_story"
        assert RUNTIME.store.get_setting("tts_engine_mode", "") == "dual_story"

        controls2, err2 = _apply_parent_controls({"tts_engine_mode": "kokoro"}, advanced_token=tok)
        assert err2 is None
        assert controls2["tts_engine_mode"] == "kokoro"
    finally:
        RUNTIME.controls.tts_engine_mode = prev
