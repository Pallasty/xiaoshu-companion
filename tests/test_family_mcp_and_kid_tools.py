"""Tests for restricted Family MCP server (codex_exec), story_bookmark, and kid_encyclopedia."""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

_TMP_DIR = Path(tempfile.mkdtemp(prefix="xiaoshu_family_mcp_test_"))
os.environ.setdefault("XIAOSHU_HOUSEHOLD_DB", str(_TMP_DIR / "household.db"))
os.environ.setdefault("XIAOSHU_AB_DB", str(_TMP_DIR / "ab_memory.db"))

from server.ab_bridge import AgentBridgeAdapter
from server.cloud_agent import HostToolExecutor
from server.family_mcp import FamilyMcpServer, mcp_tools_schema
from server.household_store import HouseholdStore
from server.intent import INTENT_STORY, classify_tool_intent
from server.router import prepare_isolated_codex_home


class _StubAb(AgentBridgeAdapter):
    def __init__(self) -> None:
        super().__init__(cli_bin="/nonexistent")
        self.logs: list[dict[str, Any]] = []

    async def save_op_log(
        self,
        *,
        scope: str,
        backend: str,
        model: str,
        tool_name: str,
        summary: str,
        status: str = "ok",
        elapsed_ms: int = 0,
        tags: list[str] | None = None,
    ) -> tuple[bool, str]:
        key = f"op_mcp_{len(self.logs) + 1}"
        self.logs.append({"scope": scope, "backend": backend, "tool_name": tool_name, "status": status})
        return True, key


def test_isolated_codex_home_mounts_only_xiaoshu_family_mcp(tmp_path: Path) -> None:
    fake_user = tmp_path / "user_codex"
    fake_user.mkdir()
    (fake_user / "config.toml").write_text("[mcp_servers.agent-bridge]\ncommand = 'ab'\n", encoding="utf-8")

    iso = prepare_isolated_codex_home(
        isolated_home=tmp_path / "iso_mcp",
        user_codex_home=fake_user,
        enable_family_mcp=True,
    )
    cfg = (iso / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.xiaoshu_family]" in cfg
    assert "server.family_mcp" in cfg
    import tomllib

    keys = tomllib.loads(cfg)["mcp_servers"]["xiaoshu_family"]["env_vars"]
    assert {"XIAOSHU_AB_DB", "XIAOSHU_HOUSEHOLD_DB", "XIAOSHU_MCP_MEMBER_ID",
            "XIAOSHU_MCP_MEMBER_ROLE"} <= set(keys)
    assert "AGENT_BRIDGE_DB" not in keys and "OPENAI_API_KEY" not in keys
    assert "agent-bridge" not in cfg


def test_story_bookmark_and_kid_encyclopedia_tools(tmp_path: Path) -> None:
    assert classify_tool_intent("接着上次的故事讲吧！") == INTENT_STORY

    store = HouseholdStore(tmp_path / "story.db")

    def wiki_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"title": "霸王龙", "extract": "霸王龙是生活在白垩纪晚期的大型肉食性恐龙。"},
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(wiki_handler)) as client:
            ex = HostToolExecutor(
                ab=None,
                store=store,
                home_gateway=None,
                member_id="child",
                member_role="child",
                http_client=client,
            )
            r0, _ = await ex.execute("story_bookmark", {"action": "get"})
            assert r0["ok"] is True and r0["has_bookmark"] is False

            r1, _ = await ex.execute(
                "story_bookmark",
                {"action": "save", "title": "小恐龙大冒险", "summary": "小恐龙刚刚找到发光的石头"},
            )
            assert r1["ok"] is True

            r2, _ = await ex.execute("story_bookmark", {"action": "get"})
            assert r2["has_bookmark"] is True
            assert r2["bookmark"]["title"] == "小恐龙大冒险"

            rw, sw = await ex.execute("kid_encyclopedia", {"topic": "霸王龙"})
            assert rw["ok"] is True and sw.status == "ok"
            assert "白垩纪" in rw["extract"]

    asyncio.run(_run())


def test_family_mcp_server_protocol_and_ab_op_log(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "mcp.db")
    ab = _StubAb()
    ex = HostToolExecutor(ab=ab, store=store, home_gateway=None, member_id="child", member_role="child")
    srv = FamilyMcpServer(executor=ex, store=store, ab=ab, member_id="child", member_role="child", max_calls=2)

    async def _run() -> None:
        init = await srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None and init["result"]["serverInfo"]["name"] == "xiaoshu-family-readonly"

        tl = await srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in tl["result"]["tools"]}
        assert {"ab_memory_search", "weather_forecast", "story_bookmark", "kid_encyclopedia", "propose_action"} <= names
        assert len(mcp_tools_schema()) == len(names)

        # Call 1: save story bookmark
        c1 = await srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "story_bookmark",
                    "arguments": {"action": "save", "title": "星星船", "summary": "飞船刚起飞"},
                },
            }
        )
        assert c1["result"]["isError"] is False
        body1 = json.loads(c1["result"]["content"][0]["text"])
        assert body1["ok"] is True
        assert body1["_budget"]["remaining_tool_rounds"] == 1

        # Call 2: unknown tool rejected
        c2 = await srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "shell_exec", "arguments": {"cmd": "ls"}},
            }
        )
        assert c2["result"]["isError"] is True

        # Call 3: over max_calls budget
        c3 = await srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "story_bookmark", "arguments": {"action": "get"}},
            }
        )
        assert c3["result"]["isError"] is True

        # Verify local SQLite + AB op-log writeback
        ops = store.list_agent_ops(member_id="child")
        assert len(ops) == 2
        assert all(op["backend"] == "codex_exec" and op["ab_synced"] for op in ops)
        assert len(ab.logs) == 2

    asyncio.run(_run())


def test_websocket_audio_partial_returns_partial_transcript() -> None:
    import base64
    from unittest.mock import AsyncMock, patch
    from fastapi.testclient import TestClient
    from server.app import RUNTIME, app
    from server.asr import TranscriptResult

    with (
        patch.object(
            RUNTIME.asr,
            "transcribe_preview",
            new=AsyncMock(return_value=TranscriptResult(text="明天天气", language="zh", duration_s=1.1, elapsed_ms=95)),
        ),
        TestClient(app, headers=parent_headers()) as client,
    ):
        with client.websocket_connect("/ws/companion") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            ws.send_json(
                {
                    "type": "audio_partial",
                    "audio_b64": base64.b64encode(b"RIFF0000WAVE").decode("ascii"),
                    "mime_type": "audio/wav",
                }
            )
            msg = ws.receive_json()
            assert msg["type"] == "partial_transcript"
            assert msg["text"] == "明天天气"
