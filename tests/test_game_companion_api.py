from __future__ import annotations

import base64
import io
import os
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from server.router import RouteDecision


def _tiny_png_b64() -> str:
    img = Image.new("RGB", (64, 48), (15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_game_companion_api_full_lifecycle_sandbox_and_cooldown() -> None:
    os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
    from server.app import RUNTIME, app

    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    captured_turns = []

    async def _fake_slow_reason(session_id, turn_in, **kwargs):
        captured_turns.append((turn_in, kwargs))
        on_sent = kwargs.get("on_reply_sentence")
        if on_sent is not None:
            await on_sent("往右边走就能吃到星星啦！")
        return RouteDecision(
            route="cloud",
            emotion="excited",
            reply="往右边走就能吃到星星啦！",
            card=None,
            cloud_reason="",
            elapsed_ms=120,
            source="local_qwen4",
            vision_scene="general_scene" if turn_in.vision_frames else "",
            vision_lens_badge="👁️ 原配裸眼" if turn_in.vision_frames else "",
        )

    with (
        patch.object(RUNTIME.router, "slow_reason", side_effect=_fake_slow_reason),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 25))),
        TestClient(app) as client,
    ):
        # 1) Health & SDK static delivery
        h = client.get("/api/v1/companion/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["ok"] is True
        assert hdata["capabilities"]["sandbox_no_home_tools"] is True
        assert hdata["sdk_url"] == "/sdk/xiaoshu-game-sdk.js"

        assert client.get("/sdk/xiaoshu-game-sdk.js").status_code == 200
        assert client.get("/sdk/demo.html").status_code == 200

        # 2) Create sandboxed session
        s_resp = client.post(
            "/api/v1/companion/sessions",
            json={
                "game_id": "star_maze_unit",
                "game_name": "星光寻宝单测",
                "member_id": "child",
                "event_cooldown_s": 10.0,
            },
        )
        assert s_resp.status_code == 200
        sdata = s_resp.json()
        sid = sdata["session_id"]
        tok = sdata["session_token"]
        assert sdata["sandbox"]["home_control_allowed"] is False
        assert sdata["sandbox"]["desktop_cli_allowed"] is False

        # Wrong token rejected with 401
        bad = client.post(
            "/api/v1/companion/turn",
            headers={"X-Companion-Token": "wrong_token"},
            json={"session_id": sid, "text": "帮我开客厅功放"},
        )
        assert bad.status_code == 401

        # 3) Turn with canvas frame enforces hard sandbox invariants
        t_resp = client.post(
            "/api/v1/companion/turn",
            headers={"X-Companion-Token": tok},
            json={
                "session_id": sid,
                "text": "请看画布告诉我怎么走",
                "frames": [{"b64": _tiny_png_b64(), "mime_type": "image/png"}],
                "game_context": {"scene": "第1关", "spirit": "小狐狸"},
                "want_audio": True,
            },
        )
        assert t_resp.status_code == 200
        tdata = t_resp.json()
        assert tdata["ok"] is True
        assert "星星" in tdata["reply"]
        assert tdata["vision_lens_badge"] == "👁️ 原配裸眼"
        assert len(tdata["audio_wav_b64"]) > 10

        last_turn_in, last_kwargs = captured_turns[-1]
        assert last_turn_in.allow_external_lookup is False
        assert last_turn_in.onkyo_l1_enabled is False
        assert last_turn_in.allow_cloud_vision is False
        assert last_kwargs.get("tool_executor") is None
        assert last_turn_in.game_context is not None
        assert last_turn_in.game_context.game_id == "star_maze_unit"

        # 4) SSE streaming turn emits meta -> delta -> audio -> done
        sse_resp = client.post(
            "/api/v1/companion/turn",
            headers={"X-Companion-Token": tok},
            json={"session_id": sid, "text": "流式回答我", "stream": True, "want_audio": True},
        )
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers.get("content-type", "")
        sse_text = sse_resp.text
        assert "event: meta" in sse_text
        assert "event: delta" in sse_text
        assert "event: audio" in sse_text
        assert "event: done" in sse_text

        # 5) Event commentary cooldown anti-spam + auto achievement memory on level_clear
        ev1 = client.post(
            "/api/v1/companion/event",
            headers={"X-Companion-Token": tok},
            json={"session_id": sid, "event_type": "star_collected", "summary": "拿到第1颗星"},
        ).json()
        assert ev1["spoken"] is True
        assert ev1["throttled"] is False

        ev2 = client.post(
            "/api/v1/companion/event",
            headers={"X-Companion-Token": tok},
            json={"session_id": sid, "event_type": "star_collected", "summary": "1秒后拿到第2颗星"},
        ).json()
        assert ev2["spoken"] is False
        assert ev2["throttled"] is True
        assert ev2["cooldown_remaining_s"] > 0

        ev3 = client.post(
            "/api/v1/companion/event",
            headers={"X-Companion-Token": tok},
            json={
                "session_id": sid,
                "event_type": "level_clear",
                "summary": "6步完美通关第1关",
                "force_speak": True,
            },
        ).json()
        assert ev3["spoken"] is True
        assert ev3["memory_saved"] is not None
        assert ev3["memory_saved"]["category"] == "achievement"

        # 6) Game memory CRUD & cross-game isolation
        m_save = client.post(
            "/api/v1/companion/memory/star_maze_unit",
            json={"member_id": "child", "mem_key": "fav_spirit", "category": "preference", "content": "最喜欢小狐狸"},
        )
        assert m_save.status_code == 200
        m_list = client.get("/api/v1/companion/memory/star_maze_unit?member_id=child").json()
        keys = [m["mem_key"] for m in m_list["memories"]]
        assert "fav_spirit" in keys

        # Other game_id cannot see star_maze_unit memories
        other_list = client.get("/api/v1/companion/memory/other_game?member_id=child").json()
        assert not any(m["mem_key"] == "fav_spirit" for m in other_list["memories"])

        assert client.delete("/api/v1/companion/memory/star_maze_unit/fav_spirit?member_id=child").status_code == 200
        # Cleanup auto milestone memory
        if ev3["memory_saved"]:
            client.delete(f"/api/v1/companion/memory/star_maze_unit/{ev3['memory_saved']['mem_key']}?member_id=child")

        # 7) Close session
        d_resp = client.delete(f"/api/v1/companion/sessions/{sid}", headers={"X-Companion-Token": tok})
        assert d_resp.status_code == 200


def test_game_api_cors_allows_lan_and_blocks_public_origins() -> None:
    os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
    from server.app import app

    with TestClient(app) as client:
        ok_lan = client.options(
            "/api/v1/companion/turn",
            headers={"Origin": "http://192.168.1.88:5173"},
        )
        assert ok_lan.status_code == 204
        assert ok_lan.headers.get("access-control-allow-origin") == "http://192.168.1.88:5173"

        ok_local = client.get(
            "/api/v1/companion/health",
            headers={"Origin": "http://localhost:3000"},
        )
        assert ok_local.status_code == 200
        assert ok_local.headers.get("access-control-allow-origin") == "http://localhost:3000"

        blocked_public = client.get(
            "/api/v1/companion/health",
            headers={"Origin": "https://evil.example.com"},
        )
        assert blocked_public.status_code == 200
        assert "access-control-allow-origin" not in blocked_public.headers
