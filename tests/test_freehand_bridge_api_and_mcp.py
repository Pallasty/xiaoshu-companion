"""Tests for Xiaoshu's OpenAI-compatible API (`/v1/*`) and Parent MCP Server (`server.parent_mcp`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from server import openai_compat
from server.app import app
from server.cloud_agent import HostToolExecutor
from server.home_gateway import HomeControlGateway
from server.household_store import HouseholdStore
from server.onkyo_eiscp import OnkyoEiscpClient
from server.parent_mcp import ParentMcpServer


def test_v1_models_lists_xiaoshu_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XIAOSHU_OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(openai_compat, "resolve_secret_env", lambda _k: "")
    client = TestClient(app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    ids = [m["id"] for m in data["data"]]
    assert "xiaoshu-auto" in ids
    assert "xiaoshu-qwen4" in ids
    assert "xiaoshu-fast" in ids


def test_v1_chat_completions_anti_loop_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XIAOSHU_OPENAI_API_KEY", "secret-test-key")
    client = TestClient(app)

    # Missing Bearer token -> 401
    r = client.get("/v1/models")
    assert r.status_code == 401

    headers = {"Authorization": "Bearer secret-test-key"}
    assert client.get("/v1/models", headers=headers).status_code == 200

    # Forbidden recursive Freehand backend -> 400
    r = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "freehand_cli", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 400

    # Call depth >= 1 -> 400
    r = client.post(
        "/v1/chat/completions",
        headers={**headers, "X-Xiaoshu-Call-Depth": "1"},
        json={"model": "xiaoshu-auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 400


def test_v1_chat_completions_forwards_tools_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XIAOSHU_OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(openai_compat, "resolve_secret_env", lambda _k: "")

    captured: dict[str, Any] = {}

    async def fake_healthy(url: str) -> bool:
        return "18082" in url

    monkeypatch.setattr(openai_compat, "_is_local_healthy", fake_healthy)

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": '{"command":"ls"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        def stream(self, method: str, url: str, json: dict[str, Any], headers: dict[str, str]) -> Any:
            class _StreamCtx:
                status_code = 200

                async def __aenter__(self) -> Any:
                    return self

                async def __aexit__(self, *args: Any) -> None:
                    return None

                async def aiter_bytes(self):
                    yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    yield b"data: [DONE]\n\n"

            return _StreamCtx()

    monkeypatch.setattr(openai_compat.httpx, "AsyncClient", FakeAsyncClient)
    client = TestClient(app)

    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "xiaoshu-auto", "messages": [{"role": "user", "content": "list files"}], "tools": tools},
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Xiaoshu-Routed-Target") == "local_qwen4"
    assert captured["json"]["tools"] == tools
    assert captured["headers"]["X-Xiaoshu-Call-Depth"] == "1"
    assert resp.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"

    # Streaming SSE
    sresp = client.post(
        "/v1/chat/completions",
        json={"model": "xiaoshu-qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert sresp.status_code == 200
    assert sresp.headers.get("X-Xiaoshu-Routed-Target") == "local_qwen4"
    assert "data: [DONE]" in sresp.text


def test_parent_mcp_server_lists_and_calls_parent_tools(tmp_path: Path) -> None:
    async def _run() -> None:
        store = HouseholdStore(tmp_path / "household.db")
        gw = HomeControlGateway(onkyo=OnkyoEiscpClient(), ha_url="", ha_token_env="", mqtt_broker="")
        executor = HostToolExecutor(
            ab=None,
            store=store,
            home_gateway=gw,
            member_id="parent_1",
            member_role="parent",
            onkyo_l1_enabled=False,
        )
        srv = ParentMcpServer(
            executor=executor,
            home_gateway=gw,
            store=store,
            ab=None,
            member_id="parent_1",
            member_role="parent",
        )

        init = await srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None
        assert init["result"]["serverInfo"]["name"] == "xiaoshu-parent-mcp"

        listed = await srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert listed is not None
        names = {t["name"] for t in listed["result"]["tools"]}
        assert {
            "xiaoshu_home_devices",
            "xiaoshu_home_action",
            "xiaoshu_skills_list",
            "xiaoshu_vision_lenses",
            "xiaoshu_memories_list",
            "xiaoshu_broadcast",
        } <= names

        lenses = await srv.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "xiaoshu_vision_lenses", "arguments": {}}}
        )
        assert lenses is not None
        payload = json.loads(lenses["result"]["content"][0]["text"])
        assert payload["ok"] is True
        assert "active_policy" in payload

        bcast = await srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "xiaoshu_broadcast", "arguments": {"text": "开饭啦", "room_id": "living", "dry_run": True}},
            }
        )
        assert bcast is not None
        bpayload = json.loads(bcast["result"]["content"][0]["text"])
        assert bpayload["ok"] is True and bpayload["dry_run"] is True

    asyncio.run(_run())


def test_v1_auto_context_overflow_routing_and_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XIAOSHU_OPENAI_API_KEY", raising=False)

    async def fake_healthy(url: str) -> bool:
        return "18082" in url

    async def fake_ctx(_url: str) -> int:
        return 8192

    monkeypatch.setattr(openai_compat, "_is_local_healthy", fake_healthy)
    monkeypatch.setattr(openai_compat, "_get_local_n_ctx", fake_ctx)

    # Case 1: Overflow with no cloud key -> clear 400 diagnostic instead of blind local 8K failure.
    monkeypatch.setattr(openai_compat, "resolve_secret_env", lambda _k: "")
    client = TestClient(app)
    huge_tools = [
        {"type": "function", "function": {"name": f"t_{i}", "description": "x" * 400}}
        for i in range(100)
    ]
    r = client.post(
        "/v1/chat/completions",
        json={"model": "xiaoshu-auto", "messages": [{"role": "user", "content": "hi"}], "tools": huge_tools},
    )
    assert r.status_code == 400
    assert "8192" in r.json()["detail"]

    # Case 2: Overflow with cloud standby key -> routes to grok_http with local_ctx_overflow reason.
    monkeypatch.setattr(openai_compat, "resolve_secret_env", lambda k: "xai-test" if k == "XAI_API_KEY" else "")
    target = asyncio.run(openai_compat.resolve_upstream("xiaoshu-auto", estimated_tokens=20000))
    assert target.name == "grok_http"
    assert target.route_reason == "local_ctx_overflow"
