"""Read-only weather lookup via Open-Meteo (no API key).

The home location is host configuration only (parent-set env), never taken from the
child or from model output, so the cloud model cannot redirect the query elsewhere.
"""

from __future__ import annotations

from typing import Any

import httpx

from .config import SETTINGS

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

_WEATHER_CODES = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "有雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷暴伴冰雹",
}


def weather_code_text(code: Any) -> str:
    try:
        return _WEATHER_CODES.get(int(code), "天气多变")
    except (TypeError, ValueError):
        return "天气多变"


def home_location_configured(lat: float | None = None, lon: float | None = None) -> bool:
    lat = SETTINGS.home_lat if lat is None else lat
    lon = SETTINGS.home_lon if lon is None else lon
    return lat is not None and lon is not None


async def fetch_weather_forecast(
    when: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    lat: float | None = None,
    lon: float | None = None,
    city_label: str | None = None,
) -> dict[str, Any]:
    """Return a compact, child-safe forecast for today or tomorrow at the configured home location."""
    lat = SETTINGS.home_lat if lat is None else lat
    lon = SETTINGS.home_lon if lon is None else lon
    label = SETTINGS.home_city_label if city_label is None else city_label
    if not home_location_configured(lat, lon):
        return {
            "ok": False,
            "error": "家庭所在城市还没有设置，请爸爸妈妈在设置里填写",
        }

    day_index = 1 if (when or "").strip().lower() == "tomorrow" else 0
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto",
        "forecast_days": 2,
    }
    try:
        if http_client is not None:
            resp = await http_client.get(OPEN_METEO_URL, params=params)
        else:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
                resp = await client.get(OPEN_METEO_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return {"ok": False, "error": f"天气服务暂时没有响应：{exc}"}

    daily = data.get("daily") or {}
    try:
        return {
            "ok": True,
            "city": label or "家里",
            "day": "tomorrow" if day_index else "today",
            "date": (daily.get("time") or [""])[day_index],
            "weather": weather_code_text((daily.get("weather_code") or [None])[day_index]),
            "temp_min_c": (daily.get("temperature_2m_min") or [None])[day_index],
            "temp_max_c": (daily.get("temperature_2m_max") or [None])[day_index],
            "rain_probability_pct": (daily.get("precipitation_probability_max") or [None])[day_index],
        }
    except (IndexError, TypeError):
        return {"ok": False, "error": "天气数据格式异常"}


async def geocode_city(
    city: str,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Resolve a city name to (city_label, lat, lon) via Open-Meteo Geocoding (free, no key)."""
    clean = (city or "").strip()[:40]
    if not clean:
        return {"ok": False, "error": "城市名不能为空"}
    params = {"name": clean, "count": 1, "language": "zh", "format": "json"}
    try:
        if http_client is not None:
            resp = await http_client.get(OPEN_METEO_GEOCODE_URL, params=params)
        else:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
                resp = await client.get(OPEN_METEO_GEOCODE_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return {"ok": False, "error": f"城市解析服务暂不可用：{exc}"}

    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        return {"ok": False, "error": f"未找到城市：{clean}"}
    top = results[0]
    try:
        return {
            "ok": True,
            "city": str(top.get("name") or clean),
            "admin1": str(top.get("admin1") or ""),
            "country": str(top.get("country") or ""),
            "lat": float(top["latitude"]),
            "lon": float(top["longitude"]),
        }
    except (KeyError, TypeError, ValueError):
        return {"ok": False, "error": "城市坐标格式异常"}
