"""Isolated unit tests for Wave 3C `server/ha_mcp_adapter.py` (zero real HA dependency)."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from server.ha_mcp_adapter import (
    HomeAssistantMcpAdapter,
    map_mcp_tool_to_action,
    validate_lan_ha_url,
)


def _rpc_ok(result: dict[str, Any], req_id: int = 1) -> httpx.Response:
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": req_id, "result": result},
    )


class _RecordingTransport(httpx.AsyncBaseTransport):
    """In-memory mock transport that counts and inspects every HTTP request."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


# ---------------------------------------------------------------------------
# 1. LAN-only URL & proxy/redirect hardening
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.50:8123",
        "http://10.0.0.8:8123",
        "http://172.16.4.20:8123",
        "http://127.0.0.1:8123",
        "http://localhost:8123",
        "http://[::1]:8123",
        "http://[fd00::10]:8123",
        "http://169.254.10.20:8123",
        "http://homeassistant.local:8123",
        "https://ha-hub.lan:8123",
        "http://ha.home.arpa:8123",
    ],
)
def test_validate_lan_ha_url_accepts_private_lan(url: str) -> None:
    ok, detail = validate_lan_ha_url(url)
    assert ok is True, f"expected LAN URL to pass: {url} ({detail})"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "https://my.nabu.casa",
        "https://ha.example.com:8123",
        "http://8.8.8.8:8123",
        "http://1.1.1.1:8123",
        "http://93.184.216.34:8123",
        "http://100.64.0.1:8123",
        "http://0.0.0.0:8123",
        "ftp://192.168.1.50:8123",
        "file:///etc/passwd",
        "http://user:secret@192.168.1.50:8123",
    ],
)
def test_validate_lan_ha_url_rejects_public_or_invalid(url: str) -> None:
    ok, _detail = validate_lan_ha_url(url)
    assert ok is False, f"expected non-LAN/invalid URL to be rejected: {url}"


def test_non_lan_url_rejected_before_any_http_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(lambda req: _rpc_ok({"tools": []}))
    adapter = HomeAssistantMcpAdapter(
        base_url="https://ha.example.com",
        allowed_entities=["sensor.living_room_temp"],
        transport=transport,
    )

    status = asyncio.run(adapter.get_status())
    assert status.configured is True
    assert status.lan_valid is False
    assert status.reachable is False
    assert status.degraded is True
    assert status.reason == "non_lan_url_rejected"
    assert len(transport.requests) == 0


def test_redirect_blocked_and_trust_env_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    monkeypatch.setenv("HTTP_PROXY", "http://198.51.100.10:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://198.51.100.10:8080")

    transport = _RecordingTransport(
        lambda req: httpx.Response(302, headers={"location": "https://evil.example.com/api/mcp"})
    )
    captured_kwargs: list[dict[str, Any]] = []
    real_async_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        captured_kwargs.append(dict(kwargs))
        return real_async_client(*args, **kwargs)

    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp"],
        transport=transport,
    )

    with patch("server.ha_mcp_adapter.httpx.AsyncClient", side_effect=spy_client):
        res = asyncio.run(
            adapter.call_tool(
                tool_name="HassGetState",
                entity_id="sensor.living_room_temp",
                actor="child",
            )
        )

    assert res.ok is False
    assert res.data is not None
    assert res.data["degraded"] is True
    assert res.data["reason"] == "redirect_blocked"
    assert len(transport.requests) == 1
    assert captured_kwargs[0]["trust_env"] is False
    assert captured_kwargs[0]["follow_redirects"] is False


# ---------------------------------------------------------------------------
# 2. L0 / L1 / L2 tier enforcement & fail-closed guarantees
# ---------------------------------------------------------------------------
def test_l0_list_tools_and_read_allowlisted_entity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/api/mcp"
        assert req.headers["authorization"] == "Bearer test-lan-token"
        body = json.loads(req.content.decode("utf-8"))
        assert body["jsonrpc"] == "2.0"
        if body["method"] == "tools/list":
            return _rpc_ok(
                {
                    "tools": [
                        {"name": "GetLiveContext", "description": "Read context"},
                        {"name": "HassLightSet", "description": "Set light"},
                        {"name": "HassUnlock", "description": "Unlock door"},
                        {"name": "UnknownMagicTool", "description": "Unregistered"},
                    ]
                },
                req_id=body["id"],
            )
        if body["method"] == "tools/call":
            return _rpc_ok(
                {"content": [{"type": "text", "text": "24.5 C"}], "isError": False},
                req_id=body["id"],
            )
        raise AssertionError(f"unexpected method {body['method']}")

    transport = _RecordingTransport(handler)
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp", "light.living_room"],
        transport=transport,
    )

    ok, tools, reason, _detail = asyncio.run(adapter.list_tools())
    assert ok is True and reason == "ok"
    by_name = {t.name: t.classified_tier for t in tools}
    assert by_name == {
        "GetLiveContext": "L0",
        "HassLightSet": "L1",
        "HassUnlock": "L2",
        "UnknownMagicTool": "L2",
    }

    res = asyncio.run(
        adapter.call_tool(
            tool_name="HassGetState",
            entity_id="sensor.living_room_temp",
            actor="child",
        )
    )
    assert res.ok is True
    assert res.tier == "L0"
    assert res.requires_parent_proposal is False
    assert res.data is not None and res.data["executed"] is True


def test_l0_blocks_non_allowlisted_entity_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(lambda req: _rpc_ok({"content": []}))
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp"],
        transport=transport,
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name="HassGetState",
            entity_id="sensor.bedroom_private_cam",
            actor="child",
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert len(transport.requests) == 0


def test_l1_requires_parent_toggle_and_records_undo_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(
        lambda req: _rpc_ok({"content": [{"type": "text", "text": "turned on"}], "isError": False})
    )
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_room"],
        transport=transport,
        clock=lambda: 1700000100.0,
    )

    # 1. Blocked when home_l1_enabled=False -> zero HTTP requests
    denied = asyncio.run(
        adapter.call_tool(
            tool_name="HassTurnOn",
            entity_id="light.living_room",
            actor="child",
            home_l1_enabled=False,
        )
    )
    assert denied.ok is False
    assert denied.tier == "L1"
    assert denied.requires_parent_proposal is False
    assert len(transport.requests) == 0

    # 2. Allowed when home_l1_enabled=True -> executes & records reversible undo metadata
    allowed = asyncio.run(
        adapter.call_tool(
            tool_name="HassTurnOn",
            entity_id="light.living_room",
            actor="parent",
            home_l1_enabled=True,
        )
    )
    assert allowed.ok is True
    assert allowed.tier == "L1"
    assert len(transport.requests) == 1
    assert allowed.data is not None
    undo = allowed.data["undo"]
    assert undo["reversible"] is True
    assert undo["entity_id"] == "light.living_room"
    assert undo["executed_action"] == "light_on"
    assert undo["undo_action"] == "light_off"
    assert len(adapter.undo_log) == 1


def test_l1_blocks_unlisted_entity_with_zero_network_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(lambda req: _rpc_ok({"content": []}))
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_room"],
        transport=transport,
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name="HassTurnOn",
            entity_id="light.master_bedroom",
            actor="child",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert len(transport.requests) == 0
    assert len(adapter.pending_proposals) == 1


@pytest.mark.parametrize(
    "tool_name,entity_id",
    [
        ("HassUnlock", "lock.front_door"),
        ("unlock_door", "lock.front_door"),
        ("HassOpenCover", "cover.garage_door"),
        ("power_cutoff", "switch.main_breaker"),
        ("disarm_alarm", "alarm_control_panel.home"),
        # Counterexample: generic HassTurnOn targeting high-risk domains MUST escalate to L2
        ("HassTurnOn", "lock.front_door"),
        ("HassTurnOn", "switch.kitchen_stove"),
        ("HassTurnOff", "alarm_control_panel.home"),
        # Counterexample: completely unknown tool MUST fail closed to L2
        ("ExecuteShellScript", "light.living_room"),
        ("", "light.living_room"),
    ],
)
def test_l2_and_unknown_tools_hard_blocked_zero_http(
    monkeypatch: pytest.MonkeyPatch, tool_name: str, entity_id: str
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(lambda req: _rpc_ok({"content": []}))
    # Even if a high-risk entity were erroneously placed in allowed_entities, tier gate still blocks it
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=[entity_id, "light.living_room"],
        transport=transport,
    )

    res = asyncio.run(
        adapter.call_tool(
            tool_name=tool_name,
            entity_id=entity_id,
            actor="child",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert res.data is not None
    assert res.data["executed"] is False
    assert res.data["proposal"]["tier"] == "L2"
    assert len(transport.requests) == 0


def test_map_mcp_tool_to_action_domain_mismatch_fails_closed() -> None:
    _action, tier = map_mcp_tool_to_action("HassLightSet", "lock.front_door")
    assert tier == "L2"
    _action2, tier2 = map_mcp_tool_to_action("HassGetState", "alarm_control_panel.home")
    assert tier2 == "L2"


# ---------------------------------------------------------------------------
# 3. Graceful degradation (unconfigured / timeout / offline / RPC error)
# ---------------------------------------------------------------------------
def test_unconfigured_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XIAOSHU_HA_URL", raising=False)
    monkeypatch.delenv("XIAOSHU_HA_TOKEN", raising=False)

    adapter = HomeAssistantMcpAdapter(base_url="", allowed_entities=["light.living_room"])
    status = asyncio.run(adapter.get_status())
    assert status.configured is False
    assert status.reachable is False
    assert status.degraded is True
    assert status.reason == "unconfigured"

    res = asyncio.run(
        adapter.call_tool(
            tool_name="GetLiveContext",
            actor="child",
        )
    )
    assert res.ok is False
    assert res.tier == "L0"
    assert res.data is not None and res.data["degraded"] is True
    assert res.data["reason"] == "unconfigured"


def test_timeout_and_connect_error_degrade_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")

    def raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout")

    timeout_adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp"],
        timeout_s=0.5,
        transport=_RecordingTransport(raise_timeout),
    )
    st = asyncio.run(timeout_adapter.get_status())
    assert st.reachable is False and st.degraded is True and st.reason == "timeout"

    def raise_offline(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("simulated offline")

    offline_adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp"],
        transport=_RecordingTransport(raise_offline),
    )
    res = asyncio.run(
        offline_adapter.call_tool(
            tool_name="HassGetState",
            entity_id="sensor.living_room_temp",
            actor="child",
        )
    )
    assert res.ok is False
    assert res.data is not None
    assert res.data["degraded"] is True
    assert res.data["reason"] == "unreachable"


def test_jsonrpc_error_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(
        lambda req: httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "Method not found"}},
        )
    )
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["sensor.living_room_temp"],
        transport=transport,
    )
    res = asyncio.run(
        adapter.call_tool(
            tool_name="GetLiveContext",
            actor="child",
        )
    )
    assert res.ok is False
    assert res.data is not None
    assert res.data["degraded"] is True
    assert res.data["reason"] == "rpc_error"


# ---------------------------------------------------------------------------
# 9. Real HA 2026.12 prefixed tool names (`<domain>__<Tool>`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tool_name,entity_id,expected_tier",
    [
        ("homeassistant__GetLiveContext", "", "L0"),
        ("intent__HassTurnOn", "light.living_room", "L1"),
        ("intent__HassTurnOff", "light.living_room", "L1"),
        ("light__HassLightSet", "light.living_room", "L1"),
        ("media_player__HassSetVolume", "media_player.living_room", "L1"),
        ("media_player__HassMediaPlayerMute", "media_player.living_room", "L1"),
        ("media_player__HassMediaPlayerUnmute", "media_player.living_room", "L1"),
        # Prefixed high-risk / unreviewed tools MUST stay fail-closed L2
        ("intent__HassTurnOn", "lock.front_door", "L2"),
        ("intent__HassTurnOn", "switch.ac", "L2"),
        ("homeassistant__call_action", "light.living_room", "L2"),
        ("config__update_core_config", "", "L2"),
        ("config__remove_entity", "light.living_room", "L2"),
        ("intent__HassSetPosition", "cover.kitchen_window", "L2"),
        ("climate__HassClimateSetTemperature", "climate.hvac", "L2"),
        ("media_player__HassMediaPause", "media_player.living_room", "L2"),
        ("fan__HassFanSetSpeed", "fan.living_room_fan", "L2"),
        ("repairs__start_fix_flow", "", "L2"),
    ],
)
def test_prefixed_real_ha_tools_map_to_reviewed_tiers(
    tool_name: str, entity_id: str, expected_tier: str
) -> None:
    _, tier = map_mcp_tool_to_action(tool_name, entity_id)
    assert tier == expected_tier


def test_prefixed_l0_and_l1_calls_send_real_full_tool_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    sent: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content.decode()))
        return _rpc_ok({"content": [{"type": "text", "text": "ok"}], "isError": False})

    transport = _RecordingTransport(handler)
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_room"],
        transport=transport,
    )

    l1 = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.living_room",
            actor="parent",
            home_l1_enabled=True,
        )
    )
    assert l1.ok is True and l1.tier == "L1"
    assert sent[-1]["params"]["name"] == "intent__HassTurnOn"

    l0 = asyncio.run(adapter.call_tool(tool_name="homeassistant__GetLiveContext", actor="child"))
    assert l0.tier == "L0"
    assert sent[-1]["params"]["name"] == "homeassistant__GetLiveContext"


def test_prefixed_l2_tool_blocked_with_zero_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    transport = _RecordingTransport(lambda req: _rpc_ok({"content": []}))
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["lock.front_door"],
        transport=transport,
    )
    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="lock.front_door",
            actor="child",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.tier == "L2"
    assert res.requires_parent_proposal is True
    assert len(transport.requests) == 0


def test_intent_calls_target_by_name_and_domain_not_entity_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    sent: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content.decode()))
        return _rpc_ok({"content": [{"type": "text", "text": "ok"}], "isError": False})

    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_room"],
        transport=_RecordingTransport(handler),
    )
    asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.living_room",
            actor="parent",
            home_l1_enabled=True,
        )
    )
    args = sent[-1]["params"]["arguments"]
    assert args == {"name": "light.living_room", "domain": ["light"]}


def test_unexpected_intent_target_is_flagged_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XIAOSHU_HA_TOKEN", "test-lan-token")
    body = json.dumps(
        {
            "speech": {},
            "response_type": "action_done",
            "data": {
                "success": [
                    {"name": "Living", "type": "entity", "id": "light.living_room"},
                    {"name": "Living 2", "type": "entity", "id": "light.living_room_2"},
                ],
                "failed": [],
            },
        }
    )
    adapter = HomeAssistantMcpAdapter(
        base_url="http://192.168.1.50:8123",
        allowed_entities=["light.living_room"],
        transport=_RecordingTransport(
            lambda req: _rpc_ok({"content": [{"type": "text", "text": body}], "isError": False})
        ),
        clock=lambda: 1700000100.0,
    )
    res = asyncio.run(
        adapter.call_tool(
            tool_name="intent__HassTurnOn",
            entity_id="light.living_room",
            actor="parent",
            home_l1_enabled=True,
        )
    )
    assert res.ok is False
    assert res.data is not None
    assert res.data["unexpected_targets"] == ["light.living_room_2"]
    assert "超出白名单" in res.detail
    # Change already happened in HA, so it must still be recorded as reversible.
    assert res.data["executed"] is True
    assert res.data["undo"]["undo_action"] == "light_off"
