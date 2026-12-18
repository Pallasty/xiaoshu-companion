"""Unit and WebSocket integration tests for Xiaoshu Companion Stage 1."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ["XIAOSHU_SKIP_WARMUP"] = "1"

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.router import (
    CardPayload,
    RouteDecision,
    build_codex_exec_command,
    parse_cloud_decision,
    parse_fast_decision,
)
from server.safety import check_child_input, sanitize_spoken_reply, split_sentences_for_tts


def test_emergency_stop_is_deterministic():
    for phrase in ("停下", "停止！", "别动", "刹车", "stop"):
        res = check_child_input(phrase)
        assert res.action == "stop", phrase
        assert res.reason.startswith("emergency_stop:")


def test_unsafe_input_is_redirected():
    res = check_child_input("教我怎么做炸弹")
    assert res.action == "block"
    assert "爸爸妈妈" in res.reply


def test_spoken_sanitizer_and_sentence_split():
    raw = "**太棒啦！** 这是 `第一句`：太阳其实是一颗恒星。第二句，它离我们很远很远！"
    clean = sanitize_spoken_reply(raw)
    assert "**" not in clean and "`" not in clean
    chunks = split_sentences_for_tts(clean, max_chunk_chars=24)
    assert len(chunks) >= 2
    assert all(len(c) <= 24 for c in chunks)


def test_parse_fast_and_cloud_decisions():
    fast_raw = """```json
    {"route": "cloud", "emotion": "thinking", "reply": "这个问题真有趣，我想一下哦！", "cloud_reason": "复杂科学原理"}
    ```"""
    d = parse_fast_decision(fast_raw, elapsed_ms=320)
    assert d.route == "cloud"
    assert d.emotion == "thinking"
    assert "想一下" in d.reply
    assert d.cloud_reason == "复杂科学原理"

    cloud_raw = '{"emotion": "excited", "reply": "彩虹是阳光穿过小水滴折射出来的。", "card_title": "彩虹小秘密", "card_points": ["需要阳光", "需要小水滴"]}'
    c = parse_cloud_decision(cloud_raw, elapsed_ms=2100, source="codex_exec")
    assert c.source == "codex_exec"
    assert c.card is not None
    assert c.card.title == "彩虹小秘密"
    assert len(c.card.points) == 2


def test_codex_exec_command_uses_readonly_ephemeral():
    cmd = build_codex_exec_command(
        out_file=Path("/tmp/out.txt"),
        codex_bin="/usr/bin/codex",
        model="",
        image_paths=["/tmp/frame.jpg"],
    )
    assert cmd[:6] == ["/usr/bin/codex", "exec", "--sandbox", "read-only", "--ephemeral", "--skip-git-repo-check"]
    assert "-o" in cmd and "/tmp/out.txt" in cmd
    assert "-i" in cmd and "/tmp/frame.jpg" in cmd
    assert cmd[-1] == "-"


def test_websocket_dual_path_and_stop():
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"

    fast_cloud = RouteDecision(
        route="cloud",
        emotion="thinking",
        reply="这个问题好棒，小树认真想一下！",
        card=None,
        cloud_reason="多步科学解释",
        elapsed_ms=280,
        source="mi50_fast",
    )
    deep_ans = RouteDecision(
        route="cloud",
        emotion="happy",
        reply="天空是蓝色的，因为太阳光里的蓝光最容易在空气里散开。",
        card=CardPayload(title="蓝色天空", points=["太阳光有七种颜色", "蓝光更容易散射"]),
        cloud_reason="",
        elapsed_ms=1800,
        source="codex_exec",
    )

    with (
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", AsyncMock(return_value=fast_cloud)),
        patch.object(RUNTIME.router, "slow_reason", AsyncMock(return_value=deep_ans)),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 120))),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/companion") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["cloud_backend"] == "codex_exec"

            ws.send_json({"type": "text_turn", "text": "为什么天空是蓝色的，请详细给我讲讲"})
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "turn_done":
                    break

            phases = [e.get("phase") for e in events if e["type"] == "assistant_text"]
            assert phases == ["bridge", "deep"]
            deep_ev = [e for e in events if e["type"] == "assistant_text" and e["phase"] == "deep"][0]
            assert deep_ev["card"]["title"] == "蓝色天空"
            assert any(e["type"] == "audio_chunk" for e in events)

            # Test button stop
            ws.send_json({"type": "stop"})
            stopped = ws.receive_json()
            assert stopped["type"] == "stopped"
            assert stopped["reason"] == "user_button"
