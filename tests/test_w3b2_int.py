"""Wave 3 Batch 2 (W3B2-INT) integration wiring tests for 3C + 3E."""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from server import app as app_mod
from server.home_gateway import HomeControlGateway
from server.household_store import HouseholdStore
from server.onkyo_eiscp import OnkyoEiscpClient


class TestW3B2Integration(unittest.TestCase):
    def test_home_gateway_ha_mcp_unconfigured_and_l2_block(self) -> None:
        async def _run() -> None:
            gw = HomeControlGateway(onkyo=OnkyoEiscpClient(), ha_url="", ha_token_env="XIAOSHU_HA_TOKEN_UNSET_TEST")
            inv = await gw.list_devices_l0(onkyo_l1_enabled=False, home_l1_enabled=False)
            ha_mcp = inv["adapters"]["home_assistant_mcp"]
            self.assertFalse(ha_mcp["configured"])
            self.assertTrue(ha_mcp["degraded"])

            blocked = await gw.dispatch(
                adapter="home_assistant_mcp",
                target="lock.front_door",
                action="HassTurnOn",
                actor="parent",
                home_l1_enabled=True,
            )
            self.assertFalse(blocked.ok)
            self.assertEqual(blocked.tier, "L2")
            self.assertTrue(blocked.requires_parent_proposal)

        asyncio.run(_run())

    def test_household_broadcast_and_esp32_public_isolation_and_status(self) -> None:
        with TemporaryDirectory() as tmp:
            orig_store = app_mod.RUNTIME.store
            orig_hub = app_mod.RUNTIME.satellite_hub
            orig_socks = app_mod.RUNTIME.satellite_sockets
            try:
                app_mod.RUNTIME.store = HouseholdStore(Path(tmp) / "household.db")
                app_mod.RUNTIME.satellite_hub = app_mod.SatelliteHub()
                app_mod.RUNTIME.satellite_sockets = {}
                token, _ = app_mod.RUNTIME.issue_advanced_token("dad")
                client = TestClient(app_mod.app)

                # 1. Broadcast requires parent auth
                r_unauth = client.post(
                    "/api/household/broadcast",
                    json={"category": "meal_ready", "message": "开饭啦"},
                )
                self.assertEqual(r_unauth.status_code, 403)

                # 2. Reject personal memory in household broadcast
                r_priv = client.post(
                    "/api/household/broadcast",
                    headers={"X-Advanced-Token": token},
                    json={
                        "category": "family_notice",
                        "message": "小明的秘密",
                        "contains_personal_memory": True,
                    },
                )
                self.assertEqual(r_priv.status_code, 403)
                self.assertFalse(r_priv.json()["ok"])

                # 3. WS ESP32 satellite registers into T0_public and receives parent broadcast
                with client.websocket_connect("/ws/companion") as ws:
                    ready = ws.receive_json()
                    self.assertEqual(ready["type"], "ready")
                    ws.send_json(
                        {
                            "type": "hello",
                            "body_id": "esp32-living-1",
                            "kind": "esp32_box",
                            "room": "living_room",
                            "trust_tier": "member_terminal",
                            "idle_screensaver": True,
                        }
                    )
                    reg = ws.receive_json()
                    self.assertEqual(reg["type"], "satellite_registered")
                    self.assertEqual(reg["satellite"]["trust_tier"], "public_living_room")
                    self.assertEqual(reg["satellite"]["memory_domain"], "T0_public")
                    _ = ws.receive_json()  # member_prefs

                    # ESP32 cannot unlock personal memory even if it sends unlock_member
                    ws.send_json({"type": "unlock_member", "member_id": "child", "pin": "000000"})
                    pa = ws.receive_json()
                    self.assertEqual(pa["type"], "personal_access")
                    self.assertFalse(pa["enabled"])
                    self.assertEqual(pa["history_token"], "")

                    # Parent broadcasts meal_ready -> WS receives household_broadcast + wake_screensaver
                    r_bcast = client.post(
                        "/api/household/broadcast",
                        headers={"X-Advanced-Token": token},
                        json={"category": "meal_ready", "message": "开饭啦！"},
                    )
                    self.assertEqual(r_bcast.status_code, 200)
                    bdata = r_bcast.json()
                    self.assertTrue(bdata["ok"])
                    self.assertIn("esp32-living-1", bdata["delivered_ws_body_ids"])

                    pushed = ws.receive_json()
                    self.assertEqual(pushed["type"], "household_broadcast")
                    self.assertEqual(pushed["category"], "meal_ready")
                    self.assertTrue(pushed["wake_screensaver"])

                    # 4. Read-only status exposure on /api/household/skills & /api/parent/status
                    r_skills = client.get("/api/household/skills", headers={"X-Advanced-Token": token})
                    self.assertEqual(r_skills.status_code, 200)
                    sdata = r_skills.json()
                    self.assertEqual(sdata["turn_detector"], "vad")
                    self.assertIn("turn_calibration", sdata)
                    self.assertFalse(sdata["turn_calibration"]["privacy"]["raw_audio_persisted"])
                    self.assertIn("satellites", sdata)
                    self.assertGreaterEqual(len(sdata["satellites"]["satellites"]), 1)
                    self.assertTrue(sdata["satellites"]["event_spine_valid"])

                    r_parent = client.get("/api/parent/status", headers={"X-Advanced-Token": token})
                    self.assertEqual(r_parent.status_code, 200)
                    pdata = r_parent.json()
                    self.assertIn("satellites", pdata)
                    self.assertIn("turn_calibration", pdata)
            finally:
                app_mod.RUNTIME.store = orig_store
                app_mod.RUNTIME.satellite_hub = orig_hub
                app_mod.RUNTIME.satellite_sockets = orig_socks


if __name__ == "__main__":
    unittest.main()
