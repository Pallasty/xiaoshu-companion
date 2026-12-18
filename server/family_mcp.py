"""Minimal restricted stdio MCP server for isolated `codex_exec`.

Exposes ONLY Xiaoshu's whitelisted family tools (read-only + proposal-only) via
`HostToolExecutor`, never developer Agent-Bridge write tools or arbitrary shell access.
Every tool invocation is logged to `household.db` (`agent_ops`) and synced back to
Agent-Bridge (`companion_op_log`) under the active member's `family:*` scope.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter
from .cloud_agent import CLOUD_AGENT_TOOLS, HostToolExecutor
from .config import SETTINGS
from .home_gateway import HomeControlGateway
from .household_store import HouseholdStore, memory_scope_for_member
from .onkyo_eiscp import OnkyoEiscpClient


def mcp_tools_schema() -> list[dict[str, Any]]:
    """Convert OpenAI function-tool schemas into MCP `tools/list` descriptors."""
    out: list[dict[str, Any]] = []
    for item in CLOUD_AGENT_TOOLS:
        fn = item.get("function") or {}
        out.append(
            {
                "name": str(fn.get("name") or ""),
                "description": str(fn.get("description") or ""),
                "inputSchema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


class FamilyMcpServer:
    """In-process & stdio JSON-RPC 2.0 handler for restricted family MCP."""

    def __init__(
        self,
        *,
        executor: HostToolExecutor,
        store: HouseholdStore | None,
        ab: AgentBridgeAdapter | None,
        member_id: str,
        member_role: str,
        session_id: str = "codex_mcp",
        max_calls: int = 5,
    ) -> None:
        self.executor = executor
        self.store = store
        self.ab = ab
        self.member_id = member_id
        self.member_role = member_role
        self.session_id = session_id
        self.max_calls = max(1, min(8, int(max_calls)))
        self.calls_used = 0

    async def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = str(req.get("method") or "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and require no response
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "xiaoshu-family-readonly", "version": "1.0.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": mcp_tools_schema()},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            if self.calls_used >= self.max_calls:
                payload = {
                    "ok": False,
                    "error": f"已达到本轮最大工具调用次数上限（{self.max_calls}）",
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

            self.calls_used += 1
            res, step = await self.executor.execute(tool_name, tool_args)
            res_with_budget = dict(res)
            res_with_budget["_budget"] = {
                "remaining_tool_rounds": max(0, self.max_calls - self.calls_used),
                "steps_used": self.calls_used,
            }

            op_id = 0
            if self.store is not None:
                op_id = self.store.record_agent_op(
                    member_id=self.member_id,
                    session_id=self.session_id,
                    backend="codex_exec",
                    model=SETTINGS.codex_model or "codex-default",
                    tool_name=step.tool_name,
                    args_summary=step.args_summary,
                    result_summary=step.result_summary,
                    status=step.status,
                    elapsed_ms=step.elapsed_ms,
                )
            if self.ab is not None:
                scope = (
                    FAMILY_SHARED_SCOPE
                    if self.member_role == "guest"
                    else memory_scope_for_member(self.member_id)
                )
                ok, key_or_err = await self.ab.save_op_log(
                    scope=scope,
                    backend="codex_exec",
                    model=SETTINGS.codex_model or "codex-default",
                    tool_name=step.tool_name,
                    summary=f"args={step.args_summary} | res={step.result_summary}",
                    status=step.status,
                    elapsed_ms=step.elapsed_ms,
                )
                if ok and op_id and self.store is not None:
                    self.store.mark_agent_op_synced(op_id, key_or_err)

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res_with_budget, ensure_ascii=False)}],
                    "isError": step.status in ("rejected", "error"),
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


async def _stdio_main() -> None:
    member_id = os.environ.get("XIAOSHU_MCP_MEMBER_ID", SETTINGS.default_member_id)
    member_role = os.environ.get("XIAOSHU_MCP_MEMBER_ROLE", "child")
    session_id = os.environ.get("XIAOSHU_MCP_SESSION_ID", "codex_mcp")
    onkyo_l1 = os.environ.get("XIAOSHU_MCP_ONKYO_L1", "0") == "1"
    max_calls = int(os.environ.get("XIAOSHU_MCP_MAX_CALLS", str(SETTINGS.cloud_max_lookup_steps)))

    store = HouseholdStore(SETTINGS.household_db_path)
    ab = AgentBridgeAdapter()
    gw = HomeControlGateway(
        onkyo=OnkyoEiscpClient(),
        ha_url=SETTINGS.home_assistant_url,
        ha_token_env=SETTINGS.home_assistant_token_env,
        mqtt_broker=SETTINGS.mqtt_broker,
    )
    executor = HostToolExecutor(
        ab=ab,
        store=store,
        home_gateway=gw,
        member_id=member_id,
        member_role=member_role,
        onkyo_l1_enabled=onkyo_l1,
    )
    server = FamilyMcpServer(
        executor=executor,
        store=store,
        ab=ab,
        member_id=member_id,
        member_role=member_role,
        session_id=session_id,
        max_calls=max_calls,
    )

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    while True:
        raw_line = await reader.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        resp = await server.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(_stdio_main())
