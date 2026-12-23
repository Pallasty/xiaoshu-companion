"""Unit and WebSocket tests for Stage 2 on-demand vision, cloud privacy gate, and rich cards."""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import base64
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
_TEST_DB_DIR = tempfile.TemporaryDirectory(prefix="xiaoshu_s2_db_")
os.environ.setdefault("XIAOSHU_HOUSEHOLD_DB", str(Path(_TEST_DB_DIR.name) / "household.db"))
os.environ.setdefault("XIAOSHU_AB_DB", str(Path(_TEST_DB_DIR.name) / "ab_state.db"))

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.router import CardPayload, CognitiveRouter, RouteDecision, TurnInput, parse_fast_decision
from server.vision import VisionFrame, build_openai_multimodal_content, parse_ws_images

TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
TINY_PNG_B64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")


def test_parse_ws_images_caps_and_validates():
    frames = parse_ws_images(
        [
            {"b64": f"data:image/png;base64,{TINY_PNG_B64}", "tag": "speech_start", "ts_ms": 100},
            {"b64": TINY_PNG_B64, "mime_type": "image/png", "tag": "speech_end", "ts_ms": 900},
            {"b64": TINY_PNG_B64, "mime_type": "image/png", "tag": "extra_ignored"},
        ]
    )
    assert len(frames) == 2
    assert frames[0].mime_type == "image/png" and frames[0].tag == "speech_start"
    assert frames[1].tag == "speech_end"

    # Invalid base64 is safely dropped
    assert parse_ws_images([{"b64": "not!!valid@@base64"}]) == []

    parts = build_openai_multimodal_content("这是什么？", frames)
    assert isinstance(parts, list) and len(parts) == 3
    assert parts[0]["type"] == "image_url"
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[-1]["type"] == "text" and "这是什么" in parts[-1]["text"]


def test_card_kind_parsing():
    d = parse_fast_decision(
        '{"route":"local","emotion":"excited","reply":"我看到一只小猫！","card_kind":"vision","card_title":"看图小发现","card_points":["橘色的小猫","在晒太阳"]}',
        elapsed_ms=180,
    )
    assert d.card is not None
    assert d.card.kind == "vision"
    assert d.card.title == "看图小发现"

    d_steps = parse_fast_decision(
        '{"route":"local","emotion":"happy","reply":"折纸分两步！","card_kind":"steps","card_title":"折纸步骤","card_points":["对折成三角形","折出翅膀"]}',
        elapsed_ms=120,
    )
    assert d_steps.card is not None and d_steps.card.kind == "steps"


def test_cloud_vision_privacy_gate_and_ephemeral_cleanup():
    router = CognitiveRouter()
    frame = VisionFrame(b64=TINY_PNG_B64, mime_type="image/png", tag="snap")
    seen_cmds: list[list[str]] = []

    class FakeProc:
        returncode = 0

        async def communicate(self, _stdin: bytes):
            return b"", b""

    async def fake_exec(*cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        # Write valid JSON into the -o output file
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(
            '{"emotion":"happy","reply":"收到啦","card_kind":"vision","card_title":"画面","card_points":["清晰"]}',
            encoding="utf-8",
        )
        return FakeProc()

    with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
        # 1. Consent OFF -> MUST NOT pass -i to codex exec
        t_denied = TurnInput(text="看看这是什么", vision_frames=[frame], allow_cloud_vision=False)
        asyncio.run(router._slow_reason_codex_exec("s1", t_denied, "深度讲解"))
        assert "-i" not in seen_cmds[-1]

        # 2. Consent ON -> passes -i ephemeral file AND deletes it immediately afterwards
        t_allowed = TurnInput(text="看看这是什么", vision_frames=[frame], allow_cloud_vision=True)
        asyncio.run(router._slow_reason_codex_exec("s2", t_allowed, "深度讲解"))
        cmd_allowed = seen_cmds[-1]
        assert "-i" in cmd_allowed
        img_path = Path(cmd_allowed[cmd_allowed.index("-i") + 1])
        assert not img_path.exists()


def test_websocket_vision_turn_local_and_consent_flag(legacy_2b):
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    RUNTIME.controls.vision_cloud_consent = False
    captured: list[TurnInput] = []

    async def fake_fast(turn_in: TurnInput) -> RouteDecision:
        captured.append(turn_in)
        return RouteDecision(
            route="local",
            emotion="excited",
            reply="哇，我看到你拍的画面啦！",
            card=CardPayload(title="看图小发现", points=["画面很清晰", "仅本地 MI50 处理"], kind="vision"),
            cloud_reason="",
            elapsed_ms=150,
            source="mi50_fast",
        )

    before_vision_turns = RUNTIME.stats["vision_turns"]
    with (
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", side_effect=fake_fast),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 30))),
    ):
        client = TestClient(app, headers=parent_headers())
        with client.websocket_connect("/ws/companion") as ws:
            ws.receive_json()  # ready
            # Image-only turn (empty text -> default prompt + attached frame)
            ws.send_json(
                {
                    "type": "text_turn",
                    "text": "",
                    "images": [{"b64": TINY_PNG_B64, "mime_type": "image/png", "tag": "snap"}],
                }
            )
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "turn_done":
                    break

    assert len(captured) == 1
    assert len(captured[0].vision_frames) == 1
    assert captured[0].allow_cloud_vision is False
    assert RUNTIME.stats["vision_turns"] == before_vision_turns + 1
    ans = [e for e in events if e.get("type") == "assistant_text"][0]
    assert ans["card"]["kind"] == "vision"
