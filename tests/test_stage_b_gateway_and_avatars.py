"""Tests for the 9 Xidengpu Lotus Friends avatars and Stage B L0/L1/L2 Home Control Gateway."""

from __future__ import annotations

from conftest import parent_headers
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
_TEST_DB_DIR = tempfile.TemporaryDirectory(prefix="xiaoshu_sb_db_")
os.environ.setdefault("XIAOSHU_HOUSEHOLD_DB", str(Path(_TEST_DB_DIR.name) / "household.db"))
os.environ.setdefault("XIAOSHU_AB_DB", str(Path(_TEST_DB_DIR.name) / "ab_state.db"))

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.avatars import AVATAR_CATALOG
from server.home_gateway import GatewayActionResult, classify_action_tier
from server.onkyo_eiscp import DEFAULT_ZONES, OnkyoSnapshot, ZoneState
from server.router import RouteDecision, TurnInput


def test_all_nine_xidengpu_avatars_have_assets_and_api_exposure():
    web_dir = Path(__file__).resolve().parent.parent / "web"
    expected_ids = {
        "dengdou", "paotuan", "feiya", "mianer", "lurong", "taoqiu", "linglian", "helv", "yesui",
        "yuya", "xinghe", "chayun", "yunshu",
        "xinghang", "longya", "qinyun", "jixin",
    }
    assert {a.avatar_id for a in AVATAR_CATALOG} == expected_ids

    for spec in AVATAR_CATALOG:
        rel = spec.image_url.removeprefix("/static/")
        asset = web_dir / rel
        assert asset.exists() and asset.stat().st_size > 10_000, f"missing sprite: {asset}"
        for expr_key, expr_url in spec.expressions.items():
            expr_asset = web_dir / expr_url.removeprefix("/static/")
            assert expr_asset.exists() and expr_asset.stat().st_size > 10_000, f"missing expr {expr_key}: {expr_asset}"

    client = TestClient(app)
    resp = client.get("/api/avatars")
    assert resp.status_code == 200
    avatars = resp.json()["avatars"]
    assert expected_ids.issubset({a["id"] for a in avatars})
    by_id = {a["id"]: a for a in avatars}
    for flagship in ("yuya", "xinghe", "longya", "chayun"):
        assert set(by_id[flagship].get("expressions", {}).keys()) == {"thinking", "happy", "curious"}


def test_xidengpu_avatar_selection_persists_and_injects_persona(legacy_2b):
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    captured: list[TurnInput] = []

    async def fake_fast(turn_in: TurnInput) -> RouteDecision:
        captured.append(turn_in)
        return RouteDecision(
            route="local",
            emotion="happy",
            reply="我是夜穗，今晚一起看星星吧！",
            card=None,
            cloud_reason="",
            elapsed_ms=35,
            source="mi50_fast",
        )

    with (
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", side_effect=fake_fast),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 20))),
    ):
        client = TestClient(app, headers=parent_headers())
        with client.websocket_connect("/ws/companion") as ws:
            ws.receive_json()  # ready
            ws.send_json({"type": "set_avatar", "avatar_id": "yesui"})
            upd = ws.receive_json()
            assert upd["type"] == "avatar_updated" and upd["avatar_id"] == "yesui"

            ws.send_json({"type": "text_turn", "text": "今晚看什么星座"})
            while ws.receive_json()["type"] != "turn_done":
                pass

    assert len(captured) == 1
    assert captured[0].avatar_id == "yesui"
    assert captured[0].avatar_name == "夜穗"
    assert "夜穗" in captured[0].avatar_persona


def test_stage_b_home_gateway_l0_l1_l2_enforcement():
    assert classify_action_tier("status") == "L0"
    assert classify_action_tier("light_toggle") == "L1"
    assert classify_action_tier("unlock_door") == "L2"
    assert classify_action_tier("unknown_dangerous_op") == "L2"  # fail closed

    fake_snap = OnkyoSnapshot(
        host="192.168.1.20",
        port=60128,
        reachable=True,
        model="PR-RZ5100",
        zones=[ZoneState(d.zone_id, d.room_name, d.role, d.wired, d.max_volume_cap) for d in DEFAULT_ZONES],
    )
    RUNTIME.controls.home_l1_enabled = False
    RUNTIME.controls.onkyo_l1_enabled = False

    client = TestClient(app, headers=parent_headers())
    with patch.object(RUNTIME.onkyo, "get_status", AsyncMock(return_value=fake_snap)):
        # 1. L0 read-only inventory works cleanly
        r_l0 = client.get("/api/home/devices")
        assert r_l0.status_code == 200
        body = r_l0.json()
        assert body["ok"] is True
        assert "onkyo" in body["adapters"] and "home_assistant" in body["adapters"] and "mqtt" in body["adapters"]

        # 2. L1 home_assistant action blocked when parent toggle is OFF
        r_l1_deny = client.post(
            "/api/home/action",
            json={"adapter": "home_assistant", "target": "light.living_room", "action": "light_toggle"},
        )
        assert r_l1_deny.status_code == 403
        assert r_l1_deny.json()["tier"] == "L1"

        # 3. L1 succeeds when parent toggle is ON (mocked HA adapter)
        RUNTIME.controls.home_l1_enabled = True
        with patch.object(
            RUNTIME.home_gateway.ha,
            "execute_l1",
            AsyncMock(
                return_value=GatewayActionResult(
                    ok=True,
                    adapter="home_assistant",
                    target="light.living_room",
                    action="light_toggle",
                    tier="L1",
                    detail="ok",
                )
            ),
        ):
            r_l1_ok = client.post(
                "/api/home/action",
                json={"adapter": "home_assistant", "target": "light.living_room", "action": "light_toggle"},
            )
            assert r_l1_ok.status_code == 200 and r_l1_ok.json()["ok"] is True

        # 4. L2 high-risk action ALWAYS hard-blocked (403) + queues parent proposal even when L1 is ON
        r_l2 = client.post(
            "/api/home/action",
            json={"adapter": "home_assistant", "target": "lock.front_door", "action": "unlock_door", "actor": "child"},
        )
        assert r_l2.status_code == 403
        l2_body = r_l2.json()
        assert l2_body["tier"] == "L2"
        assert l2_body["requires_parent_proposal"] is True
        assert "proposal_id" in l2_body

    RUNTIME.controls.home_l1_enabled = False
