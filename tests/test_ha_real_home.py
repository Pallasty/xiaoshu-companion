"""Wave 4A tests: Real-home HA friendly-name+area disambiguation, room summaries, and Bosch read-only."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from server.ha_bosch_readonly import (
    guard_bosch_action,
    is_bosch_appliance_entity,
    is_bosch_read_only_safe,
)
from server.ha_mcp_adapter import HomeAssistantMcpAdapter


def _make_mock_transport(
    calls: list[dict[str, Any]],
    *,
    states_payload: list[dict[str, Any]] | None = None,
    redirect_states: bool = False,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/states"):
            calls.append({"method": "GET", "path": request.url.path})
            if redirect_states:
                return httpx.Response(302, headers={"location": "https://evil.example/steal"})
            return httpx.Response(200, json=states_payload or [])

        body = json.loads(request.content.decode("utf-8"))
        calls.append({"method": "POST", "path": request.url.path, "body": body})
        params = body.get("params") or {}
        args = params.get("arguments") or {}
        target_name = args.get("name", "")
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body.get("id", 1),
                "result": {
                    "isError": False,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "speech": {"plain": {"speech": "Turned on light"}},
                                    "data": {"success": [{"id": "light.living_main", "name": target_name}]},
                                }
                            ),
                        }
                    ],
                },
            },
        )

    return httpx.MockTransport(handler)


def test_disambiguation_uses_friendly_name_and_area_when_unique(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_main", "light.bedroom_main"],
        transport=_make_mock_transport(calls),
    )
    adapter.register_entities(
        [
            {
                "entity_id": "light.living_main",
                "state": "off",
                "attributes": {"friendly_name": "主灯", "area_name": "客厅"},
            },
            {
                "entity_id": "light.bedroom_main",
                "state": "off",
                "attributes": {"friendly_name": "主灯", "area_name": "卧室"},
            },
        ]
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.living_main",
            actor="dad",
            home_l1_enabled=True,
        )
    )
    assert res.ok is True
    assert len(calls) == 1
    sent_args = calls[0]["body"]["params"]["arguments"]
    assert sent_args["name"] == "主灯"
    assert sent_args["area"] == "客厅"
    assert sent_args["domain"] == ["light"]
    assert "entity_id" not in sent_args


def test_disambiguation_blocks_same_name_same_area_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_main_1", "light.living_main_2"],
        transport=_make_mock_transport(calls),
    )
    adapter.register_entities(
        [
            {
                "entity_id": "light.living_main_1",
                "state": "off",
                "attributes": {"friendly_name": "主灯", "area_name": "客厅"},
            },
            {
                "entity_id": "light.living_main_2",
                "state": "off",
                "attributes": {"friendly_name": "主灯", "area_name": "客厅"},
            },
        ]
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.living_main_1",
            actor="dad",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert len(calls) == 0  # Fail-closed BEFORE any HTTP call!
    assert res.data is not None
    assert res.data["ambiguous_entity_name"] is True
    assert res.data["colliding_entities"] == ["light.living_main_1", "light.living_main_2"]


def test_disambiguation_blocks_same_name_without_area_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.lamp_a", "light.lamp_b"],
        transport=_make_mock_transport(calls),
    )
    adapter.register_entities(
        [
            {"entity_id": "light.lamp_a", "state": "off", "attributes": {"friendly_name": "台灯"}},
            {"entity_id": "light.lamp_b", "state": "off", "attributes": {"friendly_name": "台灯"}},
        ]
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.lamp_a",
            actor="dad",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert len(calls) == 0
    assert res.data is not None
    assert res.data["colliding_entities"] == ["light.lamp_a", "light.lamp_b"]


def test_sync_entity_registry_and_room_summary_respects_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    states = [
        {
            "entity_id": "light.living_main",
            "state": "on",
            "attributes": {"friendly_name": "客厅主灯", "area_name": "客厅"},
        },
        {
            "entity_id": "sensor.living_temp",
            "state": "23.5",
            "attributes": {"friendly_name": "客厅温度", "area_name": "客厅", "unit_of_measurement": "°C"},
        },
        {
            "entity_id": "lock.living_door",
            "state": "locked",
            "attributes": {"friendly_name": "入户门锁", "area_name": "客厅"},
        },
        {
            "entity_id": "light.secret_unlisted",
            "state": "on",
            "attributes": {"friendly_name": "未授权灯", "area_name": "客厅"},
        },
    ]
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_main", "sensor.living_temp", "lock.living_door"],
        transport=_make_mock_transport(calls, states_payload=states),
    )

    ok, count, reason, _ = asyncio.run(adapter.sync_entity_registry())
    assert ok is True
    assert count == 4
    assert reason == "ok"

    room = adapter.summarize_room("客厅")
    assert room["entities_count"] == 2
    assert room["active_lights"] == ["客厅主灯"]
    assert [s["entity_id"] for s in room["sensors"]] == ["sensor.living_temp"]
    # High-risk lock and non-allowlisted light must never appear in room summary
    returned_ids = {e["entity_id"] for e in room["entities"]}
    assert "lock.living_door" not in returned_ids
    assert "light.secret_unlisted" not in returned_ids


def test_sync_entity_registry_blocks_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=[],
        transport=_make_mock_transport(calls, redirect_states=True),
    )
    ok, count, reason, _ = asyncio.run(adapter.sync_entity_registry())
    assert ok is False
    assert count == 0
    assert reason == "redirect_blocked"


def test_bosch_home_connect_strict_readonly_and_summaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    calls: list[dict[str, Any]] = []
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=[
            "sensor.bosch_dishwasher_operation_state",
            "sensor.bosch_dishwasher_program_progress",
            "sensor.bosch_dishwasher_remaining_program_time",
            "binary_sensor.bosch_dishwasher_door",
            "sensor.bosch_oven_current_cavity_temperature",
            "fan.bosch_hood_extractor",
        ],
        transport=_make_mock_transport(calls),
    )
    adapter.register_entities(
        [
            {
                "entity_id": "sensor.bosch_dishwasher_operation_state",
                "state": "Run",
                "attributes": {"friendly_name": "博世洗碗机运行状态", "area_name": "厨房"},
            },
            {
                "entity_id": "sensor.bosch_dishwasher_program_progress",
                "state": "65",
                "attributes": {"friendly_name": "博世洗碗机进度", "area_name": "厨房", "unit_of_measurement": "%"},
            },
            {
                "entity_id": "sensor.bosch_dishwasher_remaining_program_time",
                "state": "25分钟",
                "attributes": {"friendly_name": "博世洗碗机剩余时间", "area_name": "厨房"},
            },
            {
                "entity_id": "binary_sensor.bosch_dishwasher_door",
                "state": "off",
                "attributes": {"friendly_name": "博世洗碗机机门", "area_name": "厨房"},
            },
            {
                "entity_id": "sensor.bosch_oven_current_cavity_temperature",
                "state": "180",
                "attributes": {"friendly_name": "博世烤箱温度", "area_name": "厨房", "unit_of_measurement": "°C"},
            },
            {
                "entity_id": "fan.bosch_hood_extractor",
                "state": "off",
                "attributes": {"friendly_name": "博世油烟机", "area_name": "厨房"},
            },
            {
                "entity_id": "sensor.unlisted_bosch_washer_operation_state",
                "state": "Run",
                "attributes": {"friendly_name": "未白名单洗衣机", "area_name": "阳台"},
            },
        ]
    )

    # 1. Attempting an L1 turn-on on a Bosch appliance (even in `fan` domain!) MUST hard-block before HTTP
    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="fan.bosch_hood_extractor",
            actor="dad",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert len(calls) == 0
    assert res.data is not None
    assert res.data["bosch_readonly_blocked"] is True

    # 2. Pure unit helper checks
    assert is_bosch_appliance_entity("sensor.bosch_dishwasher_operation_state") is True
    assert is_bosch_read_only_safe("sensor.bosch_dishwasher_operation_state") is True
    assert is_bosch_read_only_safe("switch.bosch_dishwasher_power") is False
    ok_l0, _ = guard_bosch_action("sensor.bosch_dishwasher_operation_state", "L0")
    assert ok_l0 is True
    ok_l1, _ = guard_bosch_action("light.bosch_oven_lamp", "L1")
    assert ok_l1 is False

    # 3. Spoken L0 summaries cover allowlisted dishwasher + oven, ignoring unlisted washer & fan control
    summaries = adapter.get_bosch_appliance_summaries()
    by_kind = {s.appliance_kind: s for s in summaries}
    assert set(by_kind.keys()) == {"dishwasher", "oven"}
    dw = by_kind["dishwasher"]
    assert dw.operation_state == "运行中"
    assert dw.progress_pct == "65%"
    assert dw.remaining_time == "25分钟"
    assert dw.door_state == "已关闭"
    assert "厨房洗碗机" in dw.spoken_summary
    assert "运行中" in dw.spoken_summary
    assert "65%" in dw.spoken_summary

    oven = by_kind["oven"]
    assert oven.temperature == "180°C"
    assert "厨房烤箱" in oven.spoken_summary
