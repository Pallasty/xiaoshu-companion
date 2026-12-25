"""Parent-level stdio MCP server exposing Xiaoshu's household capabilities to Freehand and developer agents.

Includes all whitelisted tools from `FamilyMcpServer` (memory search, home status, proposals, etc.) plus
parent-level tools:
- `xiaoshu_home_devices`: unified L0 read-only inventory across Onkyo, Home Assistant, and MQTT
- `xiaoshu_home_action`: L0/L1/L2 home control gateway dispatch (L2 actions auto-blocked + proposal queued)
- `xiaoshu_skills_list`: query Xiaoshu skill catalog and member skill progress
- `xiaoshu_vision_lenses`: inspect active RSI vision-lens policy and stats
- `xiaoshu_memories_list`: list household/member memories stored in Xiaoshu
- `xiaoshu_broadcast`: queue/send a family announcement (supports dry_run and room targeting)

Launch via:
    /4TNVMe3/xiaoshu-companion-runtime/venv/bin/python -m server.parent_mcp
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter
from .cloud_agent import HostToolExecutor
from .config import SETTINGS
from .family_mcp import FamilyMcpServer, mcp_tools_schema
from .home_gateway import HomeControlGateway
from .household_store import HouseholdStore, memory_scope_for_member
from .onkyo_eiscp import OnkyoEiscpClient
from .skill_catalog import directory as skill_directory
from .vision_lenses import (
    ALL_VISION_SCENES,
    choose_lenses_with_rsi,
    format_lens_badge,
    lens_combo_key,
)

PARENT_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "xiaoshu_home_devices",
        "description": "List unified L0 read-only inventory of local home devices (Onkyo, Home Assistant, MQTT).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "xiaoshu_home_action",
        "description": (
            "Dispatch a home device action through Xiaoshu's L0/L1/L2 safety gateway. "
            "L0 is read-only; L1 requires parent L1 enabled; L2 high-risk actions are blocked and queued as a proposal."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter": {"type": "string", "description": "Adapter name, e.g. 'onkyo', 'ha', or 'mqtt'"},
                "target": {"type": "string", "description": "Target device/entity identifier"},
                "action": {"type": "string", "description": "Action name, e.g. 'status', 'power', 'volume', 'mute'"},
                "value": {"description": "Optional action parameter value"},
            },
            "required": ["adapter", "target", "action"],
        },
    },
    {
        "name": "xiaoshu_skills_list",
        "description": "List Xiaoshu's skill catalog and member/public skill summaries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "description": "Optional filter: 'all', 'catalog', or 'summary'", "default": "all"},
            },
        },
    },
    {
        "name": "xiaoshu_vision_lenses",
        "description": "Inspect Xiaoshu's active RSI vision-lens scene policies and historical objective statistics.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "xiaoshu_memories_list",
        "description": "List recent household or member memories from Xiaoshu's local store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "member_id": {"type": "string", "description": "Optional member_id filter"},
                "limit": {"type": "integer", "description": "Max entries to return (1..50)", "default": 20},
            },
        },
    },
    {
        "name": "xiaoshu_broadcast",
        "description": "Send or preview a family broadcast announcement to a target room (or all rooms).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Announcement text (max 300 chars)"},
                "room_id": {"type": "string", "description": "Target room ID or 'all'", "default": "all"},
                "dry_run": {"type": "boolean", "description": "Preview without dispatching", "default": False},
            },
            "required": ["text"],
        },
    },
]

_PARENT_TOOL_NAMES = frozenset(t["name"] for t in PARENT_MCP_TOOLS)


def parent_mcp_tools_schema() -> list[dict[str, Any]]:
    return [*mcp_tools_schema(), *PARENT_MCP_TOOLS]


class ParentMcpServer:
    """Extends `FamilyMcpServer` with parent-tier Xiaoshu tools and audit logging."""

    def __init__(
        self,
        *,
        executor: HostToolExecutor,
        home_gateway: HomeControlGateway,
        store: HouseholdStore | None,
        ab: AgentBridgeAdapter | None,
        member_id: str,
        member_role: str = "parent",
        session_id: str = "freehand_mcp",
        onkyo_l1_enabled: bool = False,
        home_l1_enabled: bool = False,
        max_calls: int = 100,
    ) -> None:
        self.base = FamilyMcpServer(
            executor=executor,
            store=store,
            ab=ab,
            member_id=member_id,
            member_role=member_role,
            session_id=session_id,
            max_calls=max_calls,
        )
        self.home_gateway = home_gateway
        self.store = store
        self.ab = ab
        self.member_id = member_id
        self.member_role = member_role
        self.session_id = session_id
        self.onkyo_l1_enabled = onkyo_l1_enabled
        self.home_l1_enabled = home_l1_enabled

    async def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = str(req.get("method") or "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "xiaoshu-parent-mcp", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": parent_mcp_tools_schema()},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            if tool_name in _PARENT_TOOL_NAMES:
                return await self._call_parent_tool(req_id, tool_name, tool_args)

        return await self.base.handle_request(req)

    async def _call_parent_tool(
        self, req_id: Any, tool_name: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        started = time.perf_counter()
        status = "ok"
        try:
            payload = await self._dispatch_parent_tool(tool_name, args)
            if not payload.get("ok", True):
                status = "rejected"
        except Exception as exc:  # noqa: BLE001
            status = "error"
            payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if self.store is not None:
            try:
                self.store.record_agent_op(
                    member_id=self.member_id,
                    session_id=self.session_id,
                    backend="freehand_mcp",
                    model="mcp-client",
                    tool_name=tool_name,
                    args_summary="",
                    result_summary="",
                    status=status,
                    elapsed_ms=elapsed_ms,
                )
            except Exception:
                pass
        if self.ab is not None and self.member_role != "guest":
            scope = (
                FAMILY_SHARED_SCOPE
                if self.member_role == "guest"
                else memory_scope_for_member(self.member_id)
            )
            try:
                await self.ab.save_op_log(
                    scope=scope,
                    backend="freehand_mcp",
                    model="mcp-client",
                    tool_name=tool_name,
                    summary="parent mcp tool call",
                    status=status,
                    elapsed_ms=elapsed_ms,
                )
            except Exception:
                pass

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": status in ("rejected", "error"),
            },
        }

    async def _dispatch_parent_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "xiaoshu_home_devices":
            inv = await self.home_gateway.list_devices_l0(
                onkyo_l1_enabled=self.onkyo_l1_enabled,
                home_l1_enabled=self.home_l1_enabled,
            )
            return {"ok": True, **inv}

        if tool_name == "xiaoshu_home_action":
            adapter = str(args.get("adapter") or "").strip()
            target = str(args.get("target") or "").strip()
            action = str(args.get("action") or "").strip()
            value = args.get("value")
            if not (adapter and target and action):
                return {"ok": False, "error": "adapter, target, and action are required"}
            res = await self.home_gateway.dispatch(
                adapter=adapter,
                target=target,
                action=action,
                value=value,
                actor=f"freehand_mcp:{self.member_id}",
                onkyo_l1_enabled=self.onkyo_l1_enabled,
                home_l1_enabled=self.home_l1_enabled,
            )
            body = res.to_dict()
            if res.requires_parent_proposal and self.store is not None:
                prop = self.store.create_proposal(
                    member_id=self.member_id,
                    kind="family_memory",
                    title=f"L2 高危设备操作申请：{adapter}/{target} -> {action}",
                    payload={"adapter": adapter, "target": target, "action": action, "value": value, "tier": "L2"},
                    reason="由家庭设备安全网关自动拦截，需家长人工确认",
                )
                body["proposal_id"] = prop.id
            return body

        if tool_name == "xiaoshu_skills_list":
            scope = str(args.get("scope") or "all").strip().lower()
            out: dict[str, Any] = {"ok": True}
            if scope in ("all", "catalog"):
                out["catalog"] = skill_directory(self.ab)
            if scope in ("all", "summary") and self.store is not None:
                out["member"] = self.store.skill_summary()
                out["public"] = self.store.skill_summary("public")
            return out

        if tool_name == "xiaoshu_vision_lenses":
            stats = self.store.list_vision_lens_stats() if self.store is not None else {}
            active: dict[str, Any] = {}
            for sc in ALL_VISION_SCENES:
                combo, src = choose_lenses_with_rsi(sc, stats)
                active[sc] = {
                    "lenses": list(combo),
                    "combo_key": lens_combo_key(combo),
                    "badge": format_lens_badge(combo),
                    "source": src,
                }
            return {"ok": True, "active_policy": active, "stats": stats}

        if tool_name == "xiaoshu_memories_list":
            if self.store is None:
                return {"ok": False, "error": "HouseholdStore is not available"}
            limit = max(1, min(50, int(args.get("limit") or 20)))
            mid = str(args.get("member_id") or "").strip() or None
            rows = self.store.list_memories(member_id=mid, limit=limit) if hasattr(self.store, "list_memories") else []
            return {"ok": True, "count": len(rows), "memories": rows}

        if tool_name == "xiaoshu_broadcast":
            text = str(args.get("text") or "").strip()[:300]
            room_id = str(args.get("room_id") or "all").strip() or "all"
            dry_run = bool(args.get("dry_run", False))
            if not text:
                return {"ok": False, "error": "text is required"}
            if dry_run:
                return {"ok": True, "dry_run": True, "room_id": room_id, "text": text}
            proposal_id = None
            if self.store is not None:
                prop = self.store.create_proposal(
                    member_id=self.member_id,
                    kind="family_memory",
                    title=f"家庭广播（{room_id}）",
                    payload={"type": "broadcast", "room_id": room_id, "text": text},
                    reason="通过 Freehand 家长 MCP 发起的广播请求",
                )
                proposal_id = prop.id
            return {
                "ok": True,
                "queued": True,
                "room_id": room_id,
                "text": text,
                "proposal_id": proposal_id,
            }

        return {"ok": False, "error": f"Unknown parent MCP tool: {tool_name}"}


async def _stdio_main() -> None:
    member_id = os.environ.get("XIAOSHU_MCP_MEMBER_ID", SETTINGS.default_member_id)
    member_role = os.environ.get("XIAOSHU_MCP_MEMBER_ROLE", "parent")
    session_id = os.environ.get("XIAOSHU_MCP_SESSION_ID", "freehand_mcp")
    onkyo_l1 = os.environ.get("XIAOSHU_MCP_ONKYO_L1", "0") == "1"
    home_l1 = os.environ.get("XIAOSHU_MCP_HOME_L1", "0") == "1"
    max_calls = int(os.environ.get("XIAOSHU_MCP_MAX_CALLS", "100"))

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
    server = ParentMcpServer(
        executor=executor,
        home_gateway=gw,
        store=store,
        ab=ab,
        member_id=member_id,
        member_role=member_role,
        session_id=session_id,
        onkyo_l1_enabled=onkyo_l1,
        home_l1_enabled=home_l1,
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
