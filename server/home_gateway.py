"""Stage B: Unified L0/L1/L2 Home Control Permission Gateway & Thin Local Adapters.

Security tiers:
- L0 (read-only): sensor/device state inspection — always allowed offline/locally.
- L1 (reversible guarded): lights/scenes/volume/mute — requires explicit parent L1 authorization.
- L2 (high-risk / irreversible): door locks, power cutoffs, stove/heater, alarm disarm — ALWAYS
  blocked from direct execution; emits a parent-confirmation proposal requirement instead.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import httpx

from .internet_router import InternetRouter
from .onkyo_eiscp import OnkyoEiscpClient

logger = logging.getLogger("xiaoshu.home_gateway")

L0_ACTIONS = frozenset({"status", "list_states", "sensor_read"})
L1_ACTIONS = frozenset(
    {
        "mute",
        "unmute",
        "volume_up",
        "volume_down",
        "set_volume",
        "light_on",
        "light_off",
        "light_toggle",
        "scene_activate",
        "fan_toggle",
    }
)
L2_HIGH_RISK_ACTIONS = frozenset(
    {
        "unlock_door",
        "lock_door",
        "open_garage",
        "power_cutoff",
        "stove_control",
        "heater_on",
        "disarm_alarm",
        "factory_reset",
    }
)


def classify_action_tier(action: str) -> str:
    """Classify an action into L0 (read), L1 (guarded reversible), or L2 (high-risk blocked)."""
    act = (action or "").strip().lower()
    if act in L0_ACTIONS:
        return "L0"
    if act in L1_ACTIONS:
        return "L1"
    if act in L2_HIGH_RISK_ACTIONS:
        return "L2"
    # Fail closed: unknown device actions default to L2 (require parent confirmation)
    return "L2"


@dataclass(frozen=True)
class GatewayActionResult:
    ok: bool
    adapter: str
    target: str
    action: str
    tier: str  # "L0" | "L1" | "L2"
    detail: str
    requires_parent_proposal: bool = False
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "adapter": self.adapter,
            "target": self.target,
            "action": self.action,
            "tier": self.tier,
            "detail": self.detail,
            "requires_parent_proposal": self.requires_parent_proposal,
            "data": self.data,
        }


class HomeAssistantThinAdapter:
    """Optional local-LAN Home Assistant REST adapter (works offline on LAN, graceful when unconfigured)."""

    def __init__(self, base_url: str = "", token_env: str = "XIAOSHU_HA_TOKEN") -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.token_env = token_env

    @property
    def configured(self) -> bool:
        return bool(self.base_url and os.environ.get(self.token_env, "").strip())

    def _headers(self) -> dict[str, str]:
        token = os.environ.get(self.token_env, "").strip()
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    async def get_summary(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "adapter": "home_assistant",
                "configured": False,
                "reachable": False,
                "entities_count": 0,
                "detail": "未配置局域网 Home Assistant（设置 XIAOSHU_HA_URL 与令牌环境变量后即自动接入）",
            }
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{self.base_url}/api/states", headers=self._headers())
                r.raise_for_status()
                states = r.json()
            count = len(states) if isinstance(states, list) else 0
            return {
                "adapter": "home_assistant",
                "configured": True,
                "reachable": True,
                "entities_count": count,
                "detail": f"已连接局域网 Home Assistant（{count} 个实体）",
            }
        except Exception as exc:
            return {
                "adapter": "home_assistant",
                "configured": True,
                "reachable": False,
                "entities_count": 0,
                "detail": f"Home Assistant 暂不可达：{exc}",
            }

    async def execute_l1(self, target: str, action: str, value: Any = None) -> GatewayActionResult:
        if not self.configured:
            return GatewayActionResult(
                ok=False,
                adapter="home_assistant",
                target=target,
                action=action,
                tier="L1",
                detail="Home Assistant 尚未配置",
            )
        service_map = {
            "light_on": ("light", "turn_on"),
            "light_off": ("light", "turn_off"),
            "light_toggle": ("light", "toggle"),
            "scene_activate": ("scene", "turn_on"),
            "fan_toggle": ("fan", "toggle"),
        }
        if action not in service_map:
            return GatewayActionResult(
                ok=False,
                adapter="home_assistant",
                target=target,
                action=action,
                tier="L1",
                detail=f"不支持的 HA L1 动作：{action}",
            )
        domain, service = service_map[action]
        body: dict[str, Any] = {"entity_id": target}
        if isinstance(value, dict):
            body.update(value)
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.post(
                    f"{self.base_url}/api/services/{domain}/{service}",
                    headers=self._headers(),
                    json=body,
                )
                r.raise_for_status()
            return GatewayActionResult(
                ok=True,
                adapter="home_assistant",
                target=target,
                action=action,
                tier="L1",
                detail=f"已执行 {domain}.{service} -> {target}",
            )
        except Exception as exc:
            return GatewayActionResult(
                ok=False,
                adapter="home_assistant",
                target=target,
                action=action,
                tier="L1",
                detail=f"HA 调用失败：{exc}",
            )


async def _read_adapter(name: str, read, **kwargs) -> dict[str, Any]:
    """An unavailable source is not evidence against another device or proof of an outage."""
    try:
        result = await read(**kwargs)
        return result if isinstance(result, dict) else result.to_dict()
    except Exception as exc:
        logger.warning("L0 read failed: %s (%s)", name, type(exc).__name__)
        return {"adapter": name, "reachable": None, "read_error": True}


class HomeControlGateway:
    """Single policy gateway governing all local home adapters (Onkyo eISCP, HA/MQTT, future nodes)."""

    def __init__(
        self,
        *,
        onkyo: OnkyoEiscpClient,
        ha_url: str = "",
        ha_token_env: str = "XIAOSHU_HA_TOKEN",
        ha_allowed_entities: Any = None,
        ha_mcp: Any = None,
        mqtt_broker: str = "",
    ) -> None:
        self.internet_router = InternetRouter.configured_host()
        self.onkyo = onkyo
        self.ha = HomeAssistantThinAdapter(base_url=ha_url, token_env=ha_token_env)
        if ha_mcp is not None:
            self.ha_mcp = ha_mcp
        else:
            from .ha_mcp_adapter import HomeAssistantMcpAdapter

            self.ha_mcp = HomeAssistantMcpAdapter(
                base_url=ha_url or None,
                token_env=ha_token_env,
                allowed_entities=ha_allowed_entities,
            )
        self.mqtt_broker = (mqtt_broker or "").strip()
        self.audit_log: deque[dict[str, Any]] = deque(maxlen=50)

    def _record_audit(self, actor: str, res: GatewayActionResult) -> None:
        self.audit_log.append(
            {
                "ts": int(time.time()),
                "actor": actor,
                "adapter": res.adapter,
                "target": res.target,
                "action": res.action,
                "tier": res.tier,
                "ok": res.ok,
                "detail": res.detail,
            }
        )

    async def list_devices_l0(
        self,
        *,
        onkyo_l1_enabled: bool = False,
        home_l1_enabled: bool = False,
    ) -> dict[str, Any]:
        """L0 read-only inventory of all local home adapters."""
        onkyo, ha_summary, ha_mcp_status, router = await asyncio.gather(
            _read_adapter("onkyo", self.onkyo.get_status, l1_enabled=onkyo_l1_enabled),
            _read_adapter("home_assistant", self.ha.get_summary),
            _read_adapter("home_assistant_mcp", self.ha_mcp.get_status),
            _read_adapter("internet_router", self.internet_router.status),
        )
        mqtt_summary = {
            "adapter": "mqtt",
            "configured": bool(self.mqtt_broker),
            "broker": self.mqtt_broker or None,
            "detail": f"局域网 MQTT 已配置：{self.mqtt_broker}" if self.mqtt_broker else "未配置局域网 MQTT Broker（预留薄适配器）",
        }
        return {
            "tiers": {
                "L0": "只读状态感知（始终允许，纯局域网）",
                "L1": "可逆护栏控制（需家长开启对应 L1 授权开关）",
                "L2": "高危/不可逆动作（硬禁止直接执行，仅可生成家长确认提议）",
            },
            "policies": {
                "onkyo_l1_enabled": onkyo_l1_enabled,
                "home_l1_enabled": home_l1_enabled,
            },
            "adapters": {
                "internet_router": router,
                "onkyo": onkyo,
                "home_assistant": ha_summary,
                "home_assistant_mcp": ha_mcp_status,
                "mqtt": mqtt_summary,
            },
            "recent_audit": list(self.audit_log)[-10:],
        }

    async def dispatch(
        self,
        *,
        adapter: str,
        target: str,
        action: str,
        value: Any = None,
        actor: str = "unknown",
        onkyo_l1_enabled: bool = False,
        home_l1_enabled: bool = False,
    ) -> GatewayActionResult:
        """Enforce L0/L1/L2 permission tiers before delegating to any local adapter."""
        clean_adapter = (adapter or "").strip().lower()
        clean_action = (action or "").strip().lower()

        # 0. Home Assistant MCP policy proxy: enforces its own LAN-only, allowlist, L0/L1/L2,
        # and fail-closed gates directly on MCP tool names (e.g. HassTurnOn / GetLiveContext).
        if clean_adapter == "home_assistant_mcp":
            res = await self.ha_mcp.call_tool(
                tool_name=action,
                arguments=value if isinstance(value, dict) else None,
                entity_id=target,
                actor=actor,
                home_l1_enabled=home_l1_enabled,
            )
            self._record_audit(actor, res)
            return res

        tier = classify_action_tier(clean_action)

        # 1. Hard L2 block: NEVER execute high-risk or unknown actions directly
        if tier == "L2":
            res = GatewayActionResult(
                ok=False,
                adapter=clean_adapter or "unknown",
                target=target,
                action=clean_action,
                tier="L2",
                detail=f"安全护栏已拦截 L2 高危/未登记动作（{clean_action}），仅允许提交家长确认提议。",
                requires_parent_proposal=True,
            )
            self._record_audit(actor, res)
            return res

        # 2. L0 read-only queries
        if tier == "L0":
            data = await self.list_devices_l0(
                onkyo_l1_enabled=onkyo_l1_enabled,
                home_l1_enabled=home_l1_enabled,
            )
            res = GatewayActionResult(
                ok=True,
                adapter=clean_adapter or "gateway",
                target=target or "all",
                action=clean_action,
                tier="L0",
                detail="L0 只读状态查询成功",
                data=data,
            )
            self._record_audit(actor, res)
            return res

        # 3. L1 guarded reversible controls
        if clean_adapter == "onkyo":
            avr_res = await self.onkyo.execute_l1(
                clean_action,
                zone_id=target or "main",
                value=value,
                l1_enabled=onkyo_l1_enabled,
            )
            res = GatewayActionResult(
                ok=avr_res.ok,
                adapter="onkyo",
                target=target or "main",
                action=clean_action,
                tier="L1",
                detail=avr_res.detail,
                data=avr_res.to_dict(),
            )
            self._record_audit(actor, res)
            return res

        if clean_adapter == "home_assistant":
            if not home_l1_enabled:
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant",
                    target=target,
                    action=clean_action,
                    tier="L1",
                    detail="家长尚未开启家庭设备 L1 控制开关，已拒绝执行。",
                )
                self._record_audit(actor, res)
                return res
            res = await self.ha.execute_l1(target=target, action=clean_action, value=value)
            self._record_audit(actor, res)
            return res

        res = GatewayActionResult(
            ok=False,
            adapter=clean_adapter or "unknown",
            target=target,
            action=clean_action,
            tier="L1",
            detail=f"未知或尚未启用的本地适配器：{clean_adapter}",
        )
        self._record_audit(actor, res)
        return res
