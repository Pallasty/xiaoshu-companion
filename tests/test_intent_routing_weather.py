"""Tests for tool-intent routing rules, Open-Meteo weather tool, and intent-aware cloud prompt hints."""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import os
import tempfile
from pathlib import Path

import httpx

_TMP_DIR = Path(tempfile.mkdtemp(prefix="xiaoshu_intent_test_"))
os.environ.setdefault("XIAOSHU_HOUSEHOLD_DB", str(_TMP_DIR / "household.db"))
os.environ.setdefault("XIAOSHU_AB_DB", str(_TMP_DIR / "ab_memory.db"))

from server.cloud_agent import CLOUD_AGENT_TOOLS, HostToolExecutor
from server.intent import INTENT_HOME, INTENT_MEMORY, INTENT_WEATHER, classify_tool_intent
from server.router import CognitiveRouter, TurnInput
from server.weather import fetch_weather_forecast


def test_intent_rules_cover_weather_memory_home_and_ignore_chat() -> None:
    assert classify_tool_intent("可以帮我查查明天的天气状况吗？") == INTENT_WEATHER
    assert classify_tool_intent("明天会不会下雨，要带伞吗") == INTENT_WEATHER
    assert classify_tool_intent("你还记得我喜欢什么故事吗？") == INTENT_MEMORY
    assert classify_tool_intent("我们之前有没有聊过什么话题？") == INTENT_MEMORY
    assert classify_tool_intent("客厅功放状态怎么样") == INTENT_HOME
    # Ordinary chat must still go through the normal fast path
    assert classify_tool_intent("为什么天空是蓝色的？") is None
    assert classify_tool_intent("你好呀，今天过得怎么样") is None
    assert classify_tool_intent("") is None


def test_weather_tool_reports_unconfigured_home_location_without_network() -> None:
    res = asyncio.run(fetch_weather_forecast("today", lat=None, lon=None))
    assert res["ok"] is False
    assert "没有设置" in res["error"]


def test_weather_tool_parses_open_meteo_daily_forecast() -> None:
    payload = {
        "daily": {
            "time": ["2026-12-18", "2026-12-19"],
            "weather_code": [61, 3],
            "temperature_2m_max": [9.5, 11.0],
            "temperature_2m_min": [3.2, 4.1],
            "precipitation_probability_max": [70, 10],
        }
    }
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json=payload)

    async def _run() -> dict[str, object]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_weather_forecast(
                "tomorrow",
                http_client=client,
                lat=31.23,
                lon=121.47,
                city_label="上海",
            )

    res = asyncio.run(_run())
    assert res["ok"] is True
    assert res["city"] == "上海"
    assert res["day"] == "tomorrow"
    assert res["weather"] == "阴"
    assert res["temp_min_c"] == 4.1 and res["temp_max_c"] == 11.0
    assert res["rain_probability_pct"] == 10
    assert "latitude=31.23" in str(seen["url"])


def test_weather_tool_is_exposed_and_executed_via_host_whitelist() -> None:
    names = [t["function"]["name"] for t in CLOUD_AGENT_TOOLS]
    assert "weather_forecast" in names
    # The model must not be able to pass coordinates; the schema only allows `when`
    weather_schema = next(t for t in CLOUD_AGENT_TOOLS if t["function"]["name"] == "weather_forecast")
    assert set(weather_schema["function"]["parameters"]["properties"].keys()) == {"when"}

    executor = HostToolExecutor(ab=None, store=None, home_gateway=None, member_id="child", member_role="child")
    res, step = asyncio.run(executor.execute("weather_forecast", {"when": "sometime", "lat": 1, "lon": 2}))
    assert res["ok"] is False
    assert step.status == "rejected"


def test_tool_intent_turn_prompt_requires_tool_first() -> None:
    turn = TurnInput(text="明天会下雨吗？", allow_external_lookup=True, max_lookup_steps=2)
    msgs = CognitiveRouter._build_cloud_messages(turn, "tool_intent:weather")
    system = msgs[0]["content"]
    assert "weather_forecast" in system
    assert "请先调用对应工具" in system
    assert "不要编造" in system

    plain = CognitiveRouter._build_cloud_messages(turn, "需要更完整清晰的讲解")
    assert "请先调用对应工具" not in plain[0]["content"]


def test_household_location_persistence_and_parent_location_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from server.app import app
    from server.household_store import HouseholdStore
    from server.safety import sanitize_spoken_reply
    from server.weather import geocode_city

    # Malformed think tag cleanup check
    assert sanitize_spoken_reply("<think </think 我是小树，很高兴认识你！") == "我是小树，很高兴认识你！"

    # HouseholdStore settings persistence
    store = HouseholdStore(tmp_path / "loc.db")
    assert store.get_home_location() == ("", None, None)
    store.set_home_location("上海", 31.2304, 121.4737)
    city, lat, lon = store.get_home_location()
    assert city == "上海" and abs(lat - 31.2304) < 1e-3 and abs(lon - 121.4737) < 1e-3

    # Geocode parser
    def geo_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"name": "北京市", "admin1": "北京", "country": "中国", "latitude": 39.9042, "longitude": 116.4074}]},
        )

    async def _run_geo() -> dict[str, object]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(geo_handler)) as client:
            return await geocode_city("北京", http_client=client)

    g = asyncio.run(_run_geo())
    assert g["ok"] is True and g["city"] == "北京市"

    # Parent location API with explicit coordinates
    with TestClient(app, headers=parent_headers()) as client:
        r_post = client.post("/api/parent/location", json={"city": "上海", "lat": 31.23, "lon": 121.47})
        assert r_post.status_code == 200
        assert r_post.json()["location"] == {"city": "上海", "configured": True}

        r_get = client.get("/api/parent/location")
        assert r_get.status_code == 200
        assert r_get.json() == {"city": "上海", "configured": True}
