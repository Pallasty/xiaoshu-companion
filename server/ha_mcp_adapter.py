"""Wave 3C: LAN-Only Home Assistant `/api/mcp` Policy Proxy.

Security invariants (fail-closed):
1. LAN-only transport: rejects public/non-private URLs, disables proxy env vars
   (`trust_env=False`), and disables HTTP redirects (`follow_redirects=False`).
2. Deterministic tier & allowlist gate: every HA MCP tool call MUST pass both
   `home_gateway.classify_action_tier` and explicit entity allowlist validation
   BEFORE any HTTP request is issued.
   - L0: read-only state/tool queries allowed locally.
   - L1: reversible controls require `home_l1_enabled=True`, an allowlisted entity
     in a safe domain, and emit structured undo metadata.
   - L2 or unknown tool/entity/high-risk domain: hard-blocked (zero network call)
     and emits a structured parent-confirmation proposal.
3. Graceful degradation: unconfigured, offline, timed-out, or malformed HA responses
   never raise unhandled exceptions and never disrupt the local voice pipeline.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

import httpx

from .ha_bosch_readonly import (
    BoschApplianceSummary,
    guard_bosch_action,
    summarize_bosch_appliances,
)
from .home_gateway import GatewayActionResult, classify_action_tier

logger = logging.getLogger("xiaoshu.ha_mcp_adapter")

# Safe domains that may be read (L0) or reversibly controlled (L1) when allowlisted.
SAFE_L0_DOMAINS = frozenset(
    {
        "sensor",
        "binary_sensor",
        "weather",
        "sun",
        "light",
        "scene",
        "fan",
        "media_player",
        "timer",
    }
)
SAFE_L1_DOMAINS = frozenset({"light", "scene", "fan", "media_player"})

# High-risk domains that ALWAYS escalate to L2 regardless of tool name.
HIGH_RISK_DOMAINS = frozenset(
    {
        "lock",
        "alarm_control_panel",
        "cover",
        "climate",
        "water_heater",
        "switch",
        "siren",
        "valve",
        "script",
        "automation",
        "shell_command",
        "homeassistant",
        "update",
        "button",
    }
)

# Canonical L0 read-only MCP tool names.
HA_MCP_L0_TOOLS: dict[str, str] = {
    "GetLiveContext": "list_states",
    "HassGetState": "sensor_read",
    "HassGetCurrentTime": "status",
    "HassGetCurrentDate": "status",
    "HassGetWeather": "sensor_read",
    "status": "status",
    "list_states": "list_states",
    "sensor_read": "sensor_read",
}

# Explicit L1 MCP tool -> (allowed_domains, canonical_gateway_action)
HA_MCP_L1_TOOLS: dict[str, tuple[frozenset[str], str]] = {
    "light_on": (frozenset({"light"}), "light_on"),
    "light_off": (frozenset({"light"}), "light_off"),
    "light_toggle": (frozenset({"light"}), "light_toggle"),
    "scene_activate": (frozenset({"scene"}), "scene_activate"),
    "fan_toggle": (frozenset({"fan"}), "fan_toggle"),
    "mute": (frozenset({"media_player"}), "mute"),
    "unmute": (frozenset({"media_player"}), "unmute"),
    "volume_up": (frozenset({"media_player"}), "volume_up"),
    "volume_down": (frozenset({"media_player"}), "volume_down"),
    "set_volume": (frozenset({"media_player"}), "set_volume"),
    "HassLightSet": (frozenset({"light"}), "light_on"),
    "HassSetVolume": (frozenset({"media_player"}), "set_volume"),
}

# Domain-sensitive HA Assist generic tools: only mapped to L1 on safe domains.
HA_MCP_GENERIC_TURN_ON: dict[str, str] = {
    "light": "light_on",
    "scene": "scene_activate",
    "fan": "fan_toggle",
}
HA_MCP_GENERIC_TURN_OFF: dict[str, str] = {
    "light": "light_off",
    "fan": "fan_toggle",
}

# Explicit L2 high-risk HA MCP tool names.
HA_MCP_L2_TOOLS: dict[str, str] = {
    "HassLock": "lock_door",
    "HassUnlock": "unlock_door",
    "HassOpenCover": "open_garage",
    "HassCloseCover": "open_garage",
    "HassClimateSetTemperature": "heater_on",
    "unlock_door": "unlock_door",
    "lock_door": "lock_door",
    "open_garage": "open_garage",
    "power_cutoff": "power_cutoff",
    "stove_control": "stove_control",
    "heater_on": "heater_on",
    "disarm_alarm": "disarm_alarm",
    "factory_reset": "factory_reset",
}

# Undo mapping for reversible L1 actions.
L1_UNDO_ACTION_MAP: dict[str, str] = {
    "light_on": "light_off",
    "light_off": "light_on",
    "light_toggle": "light_toggle",
    "fan_toggle": "fan_toggle",
    "mute": "unmute",
    "unmute": "mute",
    "volume_up": "volume_down",
    "volume_down": "volume_up",
    "set_volume": "restore_previous_volume",
    "scene_activate": "restore_previous_scene",
}

_LOCAL_HOST_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")
_ENTITY_ID_RE = re.compile(r"^[a-z0-9_]{1,32}\.[a-z0-9_]{1,96}$")
_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _intent_success_targets(rpc_result: dict[str, Any]) -> list[str] | None:
    """Return entity ids HA reports as successfully targeted by an intent call, if present."""
    for item in rpc_result.get("content") or []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        try:
            payload = json.loads(item["text"])
        except ValueError:
            continue
        data = payload.get("data") if isinstance(payload, dict) else None
        success = data.get("success") if isinstance(data, dict) else None
        if isinstance(success, list):
            return [str(s.get("id", "")).lower() for s in success if isinstance(s, dict)]
    return None


def _is_private_or_local_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True strictly for loopback, RFC1918/ULA private, or link-local addresses."""
    if ip.is_unspecified or ip.is_multicast:
        return False
    if ip.is_loopback:
        return True
    if ip.is_reserved:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        # Explicitly exclude CGNAT 100.64.0.0/10 and benchmark/doc ranges.
        if ip in ipaddress.IPv4Network("100.64.0.0/10"):
            return False
        return (
            ip.is_link_local
            or ip in ipaddress.IPv4Network("10.0.0.0/8")
            or ip in ipaddress.IPv4Network("172.16.0.0/12")
            or ip in ipaddress.IPv4Network("192.168.0.0/16")
        )
    # IPv6: allow link-local and unique local (fc00::/7)
    if ip.ipv4_mapped is not None:
        return _is_private_or_local_ip(ip.ipv4_mapped)
    return ip.is_link_local or ip in ipaddress.IPv6Network("fc00::/7")


def validate_lan_ha_url(url: str) -> tuple[bool, str]:
    """Validate that `url` targets a local/private LAN Home Assistant endpoint only."""
    raw = (url or "").strip()
    if not raw:
        return False, "HA URL 为空"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False, f"仅允许 http/https 协议，收到：{parsed.scheme or '空'}"
    if parsed.username or parsed.password:
        return False, "禁止在 HA URL 中内嵌凭据"
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "HA URL 缺少主机名"

    # Try IP literal first
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if _is_private_or_local_ip(ip):
            return True, "ok"
        return False, f"拒绝非私有/公网 IP 地址：{host}"

    # Hostname validation: only localhost or explicit local LAN suffixes
    if host == "localhost":
        return True, "ok"
    if any(host.endswith(suffix) for suffix in _LOCAL_HOST_SUFFIXES):
        labels = host.split(".")
        if all(_HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
            return True, "ok"
        return False, f"非法局域网主机名：{host}"

    return False, f"拒绝非局域网域名：{host}（仅允许私有 IP、localhost 或 .local/.lan/.home.arpa）"


def extract_entity_domain(entity_id: str) -> str:
    """Return the normalized HA domain prefix if `entity_id` is syntactically valid."""
    clean = (entity_id or "").strip().lower()
    if not _ENTITY_ID_RE.fullmatch(clean):
        return ""
    return clean.split(".", 1)[0]


# Reviewed aliases for real HA 2026.12 MCP tool names (`<domain>__<Tool>`).
# Deliberately excluded (stay fail-closed L2): homeassistant__call_action,
# config__*, climate__HassClimateSetTemperature, intent__HassSetPosition,
# media_player pause/unpause, fan/vacuum/todo/humidifier/assist_satellite tools.
HA_MCP_PREFIXED_TOOL_ALIASES: dict[str, str] = {
    "homeassistant__GetLiveContext": "GetLiveContext",
    "intent__HassTurnOn": "HassTurnOn",
    "intent__HassTurnOff": "HassTurnOff",
    "light__HassLightSet": "HassLightSet",
    "media_player__HassSetVolume": "set_volume",
    "media_player__HassMediaPlayerMute": "mute",
    "media_player__HassMediaPlayerUnmute": "unmute",
}


def map_mcp_tool_to_action(tool_name: str, entity_id: str = "") -> tuple[str, str]:
    """Map an HA MCP tool + optional entity_id to `(canonical_action, tier)`.

    Always delegates final tier classification to `home_gateway.classify_action_tier`.
    Any unknown tool, invalid/high-risk domain, or mismatch fails closed to L2.
    """
    clean_tool = (tool_name or "").strip()
    clean_entity = (entity_id or "").strip().lower()
    domain = extract_entity_domain(clean_entity) if clean_entity else ""

    # Real HA MCP names carry a `<domain>__` prefix. Only explicitly reviewed
    # aliases are unwrapped; every other prefixed tool keeps its full name and
    # falls through to the fail-closed L2 branch below.
    clean_tool = HA_MCP_PREFIXED_TOOL_ALIASES.get(clean_tool, clean_tool)

    # Explicit L2 tools always fail closed to L2
    if clean_tool in HA_MCP_L2_TOOLS:
        action = HA_MCP_L2_TOOLS[clean_tool]
        return action, classify_action_tier(action)

    # L0 read-only tools
    if clean_tool in HA_MCP_L0_TOOLS:
        if domain and domain in HIGH_RISK_DOMAINS:
            # Even reading high-risk security entities (e.g. alarm code/lock) is restricted if not safe
            return f"high_risk_domain:{domain}", classify_action_tier(f"high_risk_domain:{domain}")
        action = HA_MCP_L0_TOOLS[clean_tool]
        return action, classify_action_tier(action)

        # Generic Assist TurnOn / TurnOff: domain-gated
    if clean_tool == "HassTurnOn":
        if domain in HA_MCP_GENERIC_TURN_ON:
            action = HA_MCP_GENERIC_TURN_ON[domain]
            return action, classify_action_tier(action)
        return f"unsafe_turn_on:{domain or 'missing'}", classify_action_tier(
            f"unsafe_turn_on:{domain or 'missing'}"
        )

    if clean_tool == "HassTurnOff":
        if domain in HA_MCP_GENERIC_TURN_OFF:
            action = HA_MCP_GENERIC_TURN_OFF[domain]
            return action, classify_action_tier(action)
        return f"unsafe_turn_off:{domain or 'missing'}", classify_action_tier(
            f"unsafe_turn_off:{domain or 'missing'}"
        )

    # Explicit L1 tools
    if clean_tool in HA_MCP_L1_TOOLS:
        allowed_domains, action = HA_MCP_L1_TOOLS[clean_tool]
        if domain and domain in allowed_domains:
            return action, classify_action_tier(action)
        return f"domain_mismatch:{clean_tool}:{domain or 'missing'}", classify_action_tier(
            f"domain_mismatch:{clean_tool}:{domain or 'missing'}"
        )

    # Unknown tool -> fail closed via classify_action_tier
    unknown_action = f"unknown_mcp_tool:{clean_tool or 'empty'}"
    return unknown_action, classify_action_tier(unknown_action)


@dataclass(frozen=True)
class HaEntityMeta:
    """Cached metadata for a Home Assistant entity used for disambiguation & room summaries."""

    entity_id: str
    domain: str
    friendly_name: str
    area: str = ""
    state: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "domain": self.domain,
            "friendly_name": self.friendly_name,
            "area": self.area,
            "state": self.state,
        }


def parse_ha_states_payload(items: Iterable[dict[str, Any]]) -> list[HaEntityMeta]:
    """Normalize HA `/api/states` or registry dicts into `HaEntityMeta` records."""
    parsed: list[HaEntityMeta] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("entity_id") or "").strip().lower()
        domain = extract_entity_domain(raw_id)
        if not domain:
            continue
        attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else {}
        friendly = str(
            item.get("friendly_name")
            or attrs.get("friendly_name")
            or item.get("name")
            or ""
        ).strip()
        area = str(
            item.get("area")
            or item.get("area_name")
            or attrs.get("area_name")
            or attrs.get("area")
            or ""
        ).strip()
        state = str(item.get("state") or "").strip()
        parsed.append(
            HaEntityMeta(
                entity_id=raw_id,
                domain=domain,
                friendly_name=friendly,
                area=area,
                state=state,
                attributes=dict(attrs),
            )
        )
    return parsed


@dataclass(frozen=True)
class HaMcpToolInfo:
    name: str
    description: str
    classified_tier: str  # "L0" | "L1" | "L2"
    canonical_action: str
    input_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "classified_tier": self.classified_tier,
            "canonical_action": self.canonical_action,
            "input_schema": self.input_schema,
        }


@dataclass(frozen=True)
class ParentProposal:
    proposal_id: str
    adapter: str
    tool_name: str
    entity_id: str
    canonical_action: str
    tier: str
    actor: str
    reason: str
    arguments: dict[str, Any]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "adapter": self.adapter,
            "tool_name": self.tool_name,
            "entity_id": self.entity_id,
            "canonical_action": self.canonical_action,
            "tier": self.tier,
            "actor": self.actor,
            "reason": self.reason,
            "arguments": dict(self.arguments),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class HaMcpStatus:
    configured: bool
    lan_valid: bool
    reachable: bool
    degraded: bool
    endpoint: str
    tools_count: int
    allowed_entities_count: int
    reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": "home_assistant_mcp",
            "configured": self.configured,
            "lan_valid": self.lan_valid,
            "reachable": self.reachable,
            "degraded": self.degraded,
            "endpoint": self.endpoint,
            "tools_count": self.tools_count,
            "allowed_entities_count": self.allowed_entities_count,
            "reason": self.reason,
            "detail": self.detail,
        }


class HomeAssistantMcpAdapter:
    """LAN-only policy proxy for Home Assistant official `/api/mcp` JSON-RPC 2.0 endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token_env: str = "XIAOSHU_HA_TOKEN",
        allowed_entities: Iterable[str] | None = None,
        timeout_s: float = 3.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        raw_url = os.environ.get("XIAOSHU_HA_URL", "") if base_url is None else base_url
        self.base_url = (raw_url or "").strip().rstrip("/")
        self.token_env = (token_env or "XIAOSHU_HA_TOKEN").strip()
        self.timeout_s = max(0.2, float(timeout_s))
        self._transport = transport
        self._clock = clock or time.time
        self._rpc_seq = 0

        if allowed_entities is None:
            env_allow = os.environ.get("XIAOSHU_HA_ALLOWED_ENTITIES", "")
            raw_entities = [e.strip() for e in env_allow.split(",") if e.strip()]
        else:
            raw_entities = [str(e).strip() for e in allowed_entities if str(e).strip()]

        self.allowed_entities: frozenset[str] = frozenset(
            e.lower() for e in raw_entities if _ENTITY_ID_RE.fullmatch(e.lower())
        )
        self.pending_proposals: deque[ParentProposal] = deque(maxlen=50)
        self.undo_log: deque[dict[str, Any]] = deque(maxlen=50)
        self.audit_log: deque[dict[str, Any]] = deque(maxlen=100)
        self._entity_registry: dict[str, HaEntityMeta] = {}

    def register_entities(self, entities: Iterable[HaEntityMeta | dict[str, Any]]) -> int:
        """Populate or refresh the local entity registry used for name+area disambiguation."""
        count = 0
        for entry in entities:
            if isinstance(entry, HaEntityMeta):
                meta = entry
            elif isinstance(entry, dict):
                parsed = parse_ha_states_payload([entry])
                if not parsed:
                    continue
                meta = parsed[0]
            else:
                continue
            self._entity_registry[meta.entity_id] = meta
            count += 1
        return count

    @property
    def states_endpoint(self) -> str:
        if not self.base_url:
            return ""
        root = self.base_url[:-8] if self.base_url.endswith("/api/mcp") else self.base_url
        return f"{root.rstrip('/')}/api/states"

    async def sync_entity_registry(self) -> tuple[bool, int, str, str]:
        """L0 read-only sync of LAN HA `/api/states` into the local disambiguation cache."""
        if not self.configured:
            return False, 0, "unconfigured", "未配置局域网 Home Assistant"
        lan_ok, lan_detail = self.lan_validation
        if not lan_ok:
            return False, 0, "non_lan_url_rejected", f"安全护栏拒绝 HA 地址：{lan_detail}"

        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout_s,
            "trust_env": False,
            "follow_redirects": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.get(self.states_endpoint, headers=self._headers())
        except httpx.TimeoutException:
            return False, 0, "timeout", f"HA 状态同步超时（>{self.timeout_s:.1f}s）"
        except httpx.RequestError as exc:
            return False, 0, "unreachable", f"HA 状态同步不可达（{type(exc).__name__}）"

        if 300 <= resp.status_code < 400:
            return False, 0, "redirect_blocked", "安全护栏已拦截 HA 状态同步重定向"
        if resp.status_code >= 400:
            return False, 0, "http_error", f"HA 状态同步返回 HTTP {resp.status_code}"
        try:
            payload = resp.json()
        except ValueError:
            return False, 0, "invalid_json", "HA 状态同步返回非 JSON"
        if not isinstance(payload, list):
            return False, 0, "invalid_states", "HA 状态同步响应非列表"

        parsed = parse_ha_states_payload(payload)
        self._entity_registry = {m.entity_id: m for m in parsed}
        return True, len(parsed), "ok", f"已同步 {len(parsed)} 个局域网 HA 实体"

    def resolve_l1_target(
        self, raw_entity: str
    ) -> tuple[bool, dict[str, Any], list[str], str]:
        """Resolve an allowlisted `entity_id` to HA Assist `name`/`domain`/`area` args.

        Fail-closed pre-execution disambiguation: if multiple entities in the same
        domain share the same `(friendly_name, area)` (or same `friendly_name` when
        area is missing), returns `(False, {}, colliding_ids, reason)` so `call_tool`
        blocks BEFORE issuing any network request.
        """
        domain = extract_entity_domain(raw_entity)
        meta = self._entity_registry.get(raw_entity)
        if meta is None or not meta.friendly_name:
            target_args: dict[str, Any] = {"name": raw_entity}
            if domain:
                target_args["domain"] = [domain]
            return True, target_args, [], "ok"

        norm_name = meta.friendly_name.strip().lower()
        norm_area = meta.area.strip().lower()
        colliding: list[str] = []
        for other_id, other in self._entity_registry.items():
            if other.domain != meta.domain:
                continue
            if other.friendly_name.strip().lower() != norm_name:
                continue
            if norm_area:
                if other.area.strip().lower() == norm_area:
                    colliding.append(other_id)
            else:
                colliding.append(other_id)

        if len(colliding) > 1:
            colliding.sort()
            scope = f"房间「{meta.area}」内" if meta.area else "全局（未配置房间 area）"
            return (
                False,
                {},
                colliding,
                f"同名设备冲突：{scope}有多个「{meta.friendly_name}」（{', '.join(colliding)}），已按 fail-closed 阻止执行",
            )

        target_args = {"name": meta.friendly_name}
        if domain:
            target_args["domain"] = [domain]
        if meta.area:
            target_args["area"] = meta.area
        return True, target_args, [], "ok"

    def list_room_entities(self, area: str) -> list[HaEntityMeta]:
        """Return allowlisted L0-safe entities belonging to a specific room/area."""
        want = (area or "").strip().lower()
        if not want:
            return []
        matched: list[HaEntityMeta] = []
        for eid, meta in sorted(self._entity_registry.items()):
            if eid not in self.allowed_entities:
                continue
            if meta.domain not in SAFE_L0_DOMAINS:
                continue
            if meta.area.strip().lower() == want:
                matched.append(meta)
        return matched

    def summarize_room(self, area: str) -> dict[str, Any]:
        """Build an L0 read-only room summary from allowlisted entities."""
        entities = self.list_room_entities(area)
        active_lights = [
            e.friendly_name or e.entity_id
            for e in entities
            if e.domain == "light" and e.state.lower() == "on"
        ]
        sensors = [
            {
                "entity_id": e.entity_id,
                "name": e.friendly_name or e.entity_id,
                "state": e.state,
                "unit": str(e.attributes.get("unit_of_measurement") or ""),
            }
            for e in entities
            if e.domain in ("sensor", "binary_sensor")
        ]
        return {
            "area": area,
            "entities_count": len(entities),
            "active_lights": active_lights,
            "sensors": sensors,
            "entities": [e.to_dict() for e in entities],
        }

    def get_bosch_appliance_summaries(self) -> list[BoschApplianceSummary]:
        """Return strict L0 read-only Chinese summaries for allowlisted Bosch appliances."""
        return summarize_bosch_appliances(
            self._entity_registry.values(),
            self.allowed_entities,
        )

    @property
    def mcp_endpoint(self) -> str:
        if not self.base_url:
            return ""
        if self.base_url.endswith("/api/mcp"):
            return self.base_url
        return f"{self.base_url}/api/mcp"

    @property
    def lan_validation(self) -> tuple[bool, str]:
        return validate_lan_ha_url(self.base_url)

    @property
    def configured(self) -> bool:
        return bool(self.base_url and os.environ.get(self.token_env, "").strip())

    def _headers(self) -> dict[str, str]:
        token = os.environ.get(self.token_env, "").strip()
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _next_rpc_id(self) -> int:
        self._rpc_seq += 1
        return self._rpc_seq

    def _record_audit(self, actor: str, res: GatewayActionResult) -> None:
        self.audit_log.append(
            {
                "ts": int(self._clock()),
                "actor": actor,
                "adapter": res.adapter,
                "target": res.target,
                "action": res.action,
                "tier": res.tier,
                "ok": res.ok,
                "requires_parent_proposal": res.requires_parent_proposal,
                "detail": res.detail,
            }
        )

    def _build_proposal(
        self,
        *,
        tool_name: str,
        entity_id: str,
        canonical_action: str,
        actor: str,
        reason: str,
        arguments: dict[str, Any],
    ) -> ParentProposal:
        proposal = ParentProposal(
            proposal_id=f"ha_prop_{uuid.uuid4().hex[:12]}",
            adapter="home_assistant_mcp",
            tool_name=tool_name,
            entity_id=entity_id,
            canonical_action=canonical_action,
            tier="L2",
            actor=actor,
            reason=reason,
            arguments=dict(arguments),
            created_at=self._clock(),
        )
        self.pending_proposals.append(proposal)
        return proposal

    async def _jsonrpc_post(
        self, method: str, params: dict[str, Any] | None = None
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Issue a LAN-only JSON-RPC 2.0 POST to `/api/mcp`.

        Returns `(ok, result_obj, reason_code, detail_message)`.
        Never raises; always enforces `trust_env=False` and `follow_redirects=False`.
        """
        if not self.configured:
            return (
                False,
                None,
                "unconfigured",
                "未配置局域网 Home Assistant MCP（需设置 XIAOSHU_HA_URL 与令牌环境变量）",
            )

        lan_ok, lan_detail = self.lan_validation
        if not lan_ok:
            return False, None, "non_lan_url_rejected", f"安全护栏拒绝 HA 地址：{lan_detail}"

        payload = {
            "jsonrpc": "2.0",
            "id": self._next_rpc_id(),
            "method": method,
            "params": params or {},
        }
        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout_s,
            "trust_env": False,
            "follow_redirects": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    self.mcp_endpoint,
                    headers=self._headers(),
                    json=payload,
                )
        except httpx.TimeoutException:
            return False, None, "timeout", f"局域网 HA MCP 请求超时（>{self.timeout_s:.1f}s），已降级"
        except httpx.RequestError as exc:
            return False, None, "unreachable", f"局域网 HA MCP 不可达（{type(exc).__name__}），已降级"
        except Exception as exc:  # pragma: no cover - defensive fallback
            return False, None, "transport_error", f"局域网 HA MCP 通信异常：{exc}"

        # Hard-block any HTTP redirect to prevent LAN -> public escape
        if 300 <= resp.status_code < 400:
            location = resp.headers.get("location", "")
            return (
                False,
                None,
                "redirect_blocked",
                f"安全护栏已拦截 HA HTTP 重定向（status={resp.status_code}, location={location}）",
            )

        if resp.status_code in (401, 403):
            return (
                False,
                None,
                "auth_error",
                f"HA MCP 鉴权失败（HTTP {resp.status_code}），请检查局域网令牌",
            )

        if resp.status_code >= 400:
            return False, None, "http_error", f"HA MCP 返回 HTTP {resp.status_code}"

        try:
            body = resp.json()
        except ValueError:
            return False, None, "invalid_json", "HA MCP 返回了非 JSON 响应"

        if not isinstance(body, dict) or body.get("jsonrpc") != "2.0":
            return False, None, "invalid_jsonrpc", "HA MCP 响应不符合 JSON-RPC 2.0 协议"

        if "error" in body and body["error"] is not None:
            err = body["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            return False, None, "rpc_error", f"HA MCP JSON-RPC 错误：{msg}"

        result = body.get("result")
        if not isinstance(result, dict):
            return False, None, "invalid_result", "HA MCP JSON-RPC 缺少结构化 result"

        return True, result, "ok", "ok"

    async def get_status(self) -> HaMcpStatus:
        """L0 read-only probe of LAN HA `/api/mcp` readiness; always degrades gracefully."""
        if not self.configured:
            return HaMcpStatus(
                configured=False,
                lan_valid=False,
                reachable=False,
                degraded=True,
                endpoint="",
                tools_count=0,
                allowed_entities_count=len(self.allowed_entities),
                reason="unconfigured",
                detail="未配置局域网 Home Assistant MCP，本地语音主链路不受影响",
            )

        lan_ok, lan_detail = self.lan_validation
        if not lan_ok:
            return HaMcpStatus(
                configured=True,
                lan_valid=False,
                reachable=False,
                degraded=True,
                endpoint=self.mcp_endpoint,
                tools_count=0,
                allowed_entities_count=len(self.allowed_entities),
                reason="non_lan_url_rejected",
                detail=f"拒绝非局域网地址：{lan_detail}",
            )

        ok, tools, reason, detail = await self.list_tools()
        return HaMcpStatus(
            configured=True,
            lan_valid=True,
            reachable=ok,
            degraded=not ok,
            endpoint=self.mcp_endpoint,
            tools_count=len(tools),
            allowed_entities_count=len(self.allowed_entities),
            reason=reason,
            detail=f"已连接局域网 HA MCP（{len(tools)} 个工具）" if ok else detail,
        )

    async def list_tools(self) -> tuple[bool, list[HaMcpToolInfo], str, str]:
        """L0 read-only `tools/list` call; classifies every discovered tool via `classify_action_tier`."""
        ok, result, reason, detail = await self._jsonrpc_post("tools/list", {})
        if not ok or result is None:
            return False, [], reason, detail

        raw_tools = result.get("tools", [])
        if not isinstance(raw_tools, list):
            return False, [], "invalid_tools_list", "HA MCP tools/list 返回格式异常"

        classified: list[HaMcpToolInfo] = []
        for entry in raw_tools:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            desc = str(entry.get("description") or "").strip()
            schema = entry.get("inputSchema") if isinstance(entry.get("inputSchema"), dict) else {}

            # Classify tool baseline tier: generic tools report L1 only for known safe domains;
            # unknown tools always classify as L2 (fail-closed).
            if name in HA_MCP_L0_TOOLS:
                action, tier = map_mcp_tool_to_action(name)
            elif name in HA_MCP_L1_TOOLS:
                allowed_domains, action = HA_MCP_L1_TOOLS[name]
                sample_domain = sorted(allowed_domains)[0]
                action, tier = map_mcp_tool_to_action(name, f"{sample_domain}.sample")
            elif name in ("HassTurnOn", "HassTurnOff"):
                action, tier = map_mcp_tool_to_action(name, "light.sample")
            else:
                action, tier = map_mcp_tool_to_action(name)

            classified.append(
                HaMcpToolInfo(
                    name=name,
                    description=desc,
                    classified_tier=tier,
                    canonical_action=action,
                    input_schema=schema,
                )
            )
        return True, classified, "ok", f"已获取 {len(classified)} 个 HA MCP 工具"

    async def call_tool(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        entity_id: str = "",
        actor: str = "unknown",
        home_l1_enabled: bool = False,
    ) -> GatewayActionResult:
        """Policy-gated HA MCP `tools/call` proxy.

        Enforces:
        1. Tool + entity domain mapping -> `home_gateway.classify_action_tier`.
        2. Explicit entity allowlist check (fail-closed).
        3. L0 read-only pass-through; L1 parent-toggle + undo metadata; L2/unknown hard block
           with parent proposal and ZERO underlying network calls.
        """
        args = dict(arguments or {})
        clean_tool = (tool_name or "").strip()
        raw_entity = (entity_id or str(args.get("entity_id") or "")).strip().lower()

        canonical_action, tier = map_mcp_tool_to_action(clean_tool, raw_entity)

        # 0. Strict Bosch Home Connect L0 read-only guard (NEVER allows write/control)
        if raw_entity:
            meta = self._entity_registry.get(raw_entity)
            bosch_ok, bosch_reason = guard_bosch_action(
                raw_entity,
                tier,
                friendly_name=meta.friendly_name if meta else "",
            )
            if not bosch_ok:
                proposal = self._build_proposal(
                    tool_name=clean_tool,
                    entity_id=raw_entity,
                    canonical_action=canonical_action,
                    actor=actor,
                    reason=bosch_reason,
                    arguments=args,
                )
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity,
                    action=canonical_action,
                    tier="L2",
                    detail=f"{bosch_reason}，已生成家长确认提议（{proposal.proposal_id}）。",
                    requires_parent_proposal=True,
                    data={"proposal": proposal.to_dict(), "executed": False, "bosch_readonly_blocked": True},
                )
                self._record_audit(actor, res)
                return res

        # 1. Hard L2 / unknown tool / high-risk domain block — NEVER sends HTTP request
        if tier == "L2":
            reason = f"L2 高危或未登记 HA MCP 工具/实体被硬拦截（tool={clean_tool or 'empty'}, entity={raw_entity or 'none'}）"
            proposal = self._build_proposal(
                tool_name=clean_tool,
                entity_id=raw_entity,
                canonical_action=canonical_action,
                actor=actor,
                reason=reason,
                arguments=args,
            )
            res = GatewayActionResult(
                ok=False,
                adapter="home_assistant_mcp",
                target=raw_entity or clean_tool or "unknown",
                action=canonical_action,
                tier="L2",
                detail=f"{reason}，已生成家长确认提议（{proposal.proposal_id}）。",
                requires_parent_proposal=True,
                data={"proposal": proposal.to_dict(), "executed": False},
            )
            self._record_audit(actor, res)
            return res

        # 2. Explicit entity allowlist check (fail-closed)
        if tier == "L1":
            if not raw_entity or not _ENTITY_ID_RE.fullmatch(raw_entity):
                reason = f"L1 控制必须提供合法的 entity_id（收到：{raw_entity or '空'}）"
                proposal = self._build_proposal(
                    tool_name=clean_tool,
                    entity_id=raw_entity,
                    canonical_action=canonical_action,
                    actor=actor,
                    reason=reason,
                    arguments=args,
                )
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity or "missing_entity",
                    action=canonical_action,
                    tier="L2",
                    detail=f"{reason}，按 fail-closed 拦截并转家长确认提议。",
                    requires_parent_proposal=True,
                    data={"proposal": proposal.to_dict(), "executed": False},
                )
                self._record_audit(actor, res)
                return res

            if raw_entity not in self.allowed_entities:
                reason = f"实体 {raw_entity} 不在显式白名单内"
                proposal = self._build_proposal(
                    tool_name=clean_tool,
                    entity_id=raw_entity,
                    canonical_action=canonical_action,
                    actor=actor,
                    reason=reason,
                    arguments=args,
                )
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity,
                    action=canonical_action,
                    tier="L2",
                    detail=f"安全护栏已拦截未授权实体（{raw_entity}），仅允许提交家长确认提议。",
                    requires_parent_proposal=True,
                    data={"proposal": proposal.to_dict(), "executed": False},
                )
                self._record_audit(actor, res)
                return res

            if not home_l1_enabled:
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity,
                    action=canonical_action,
                    tier="L1",
                    detail="家长尚未开启家庭设备 L1 控制开关（home_l1_enabled=False），已拒绝执行。",
                    requires_parent_proposal=False,
                    data={"executed": False},
                )
                self._record_audit(actor, res)
                return res

        elif tier == "L0" and raw_entity:
            if not _ENTITY_ID_RE.fullmatch(raw_entity) or raw_entity not in self.allowed_entities:
                reason = f"L0 查询指定实体 {raw_entity} 不在显式白名单内"
                proposal = self._build_proposal(
                    tool_name=clean_tool,
                    entity_id=raw_entity,
                    canonical_action=canonical_action,
                    actor=actor,
                    reason=reason,
                    arguments=args,
                )
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity,
                    action=canonical_action,
                    tier="L2",
                    detail=f"{reason}，已按 fail-closed 拦截。",
                    requires_parent_proposal=True,
                    data={"proposal": proposal.to_dict(), "executed": False},
                )
                self._record_audit(actor, res)
                return res

        # 3. Execute JSON-RPC `tools/call` over LAN-only client
        rpc_args = dict(args)
        if raw_entity and clean_tool in HA_MCP_PREFIXED_TOOL_ALIASES:
            # Real HA intent/Live-context tools target by `name` + `domain` (+ `area`).
            # Disambiguate against cached entity registry BEFORE sending any HTTP call.
            resolved_ok, target_args, colliding, resolve_reason = self.resolve_l1_target(raw_entity)
            if not resolved_ok:
                proposal = self._build_proposal(
                    tool_name=clean_tool,
                    entity_id=raw_entity,
                    canonical_action=canonical_action,
                    actor=actor,
                    reason=resolve_reason,
                    arguments=args,
                )
                res = GatewayActionResult(
                    ok=False,
                    adapter="home_assistant_mcp",
                    target=raw_entity,
                    action=canonical_action,
                    tier="L2",
                    detail=f"{resolve_reason}（提议 {proposal.proposal_id}）。",
                    requires_parent_proposal=True,
                    data={
                        "proposal": proposal.to_dict(),
                        "executed": False,
                        "ambiguous_entity_name": True,
                        "colliding_entities": colliding,
                    },
                )
                self._record_audit(actor, res)
                return res
            rpc_args.pop("entity_id", None)
            rpc_args.update(target_args)
        elif raw_entity and "entity_id" not in rpc_args:
            rpc_args["entity_id"] = raw_entity

        ok, rpc_result, reason_code, detail = await self._jsonrpc_post(
            "tools/call",
            {"name": clean_tool, "arguments": rpc_args},
        )
        if not ok or rpc_result is None:
            res = GatewayActionResult(
                ok=False,
                adapter="home_assistant_mcp",
                target=raw_entity or clean_tool,
                action=canonical_action,
                tier=tier,
                detail=detail,
                requires_parent_proposal=False,
                data={"degraded": True, "reason": reason_code, "executed": False},
            )
            self._record_audit(actor, res)
            return res

        is_error = bool(rpc_result.get("isError", False))
        unexpected_targets: list[str] = []
        if tier == "L1" and raw_entity and clean_tool in HA_MCP_PREFIXED_TOOL_ALIASES:
            # Name-based targeting can match more than the requested entity.
            # Detect it from HA's own success list; this is detection, not prevention.
            reported = _intent_success_targets(rpc_result)
            if reported is not None:
                unexpected_targets = [t for t in reported if t != raw_entity]
                if unexpected_targets:
                    is_error = True
        result_data: dict[str, Any] = {
            "executed": not is_error or bool(unexpected_targets),
            "tool_name": clean_tool,
            "mcp_result": rpc_result,
            "unexpected_targets": unexpected_targets,
        }

        if tier == "L1" and result_data["executed"]:
            undo_meta = {
                "undo_id": f"undo_{uuid.uuid4().hex[:10]}",
                "reversible": True,
                "entity_id": raw_entity,
                "executed_action": canonical_action,
                "undo_action": L1_UNDO_ACTION_MAP.get(canonical_action, "manual_revert"),
                "executed_tool": clean_tool,
                "actor": actor,
                "ts": self._clock(),
            }
            self.undo_log.append(undo_meta)
            result_data["undo"] = undo_meta

        res = GatewayActionResult(
            ok=not is_error,
            adapter="home_assistant_mcp",
            target=raw_entity or clean_tool,
            action=canonical_action,
            tier=tier,
            detail=(
                f"HA MCP {tier} 执行成功：{clean_tool}"
                + (f" -> {raw_entity}" if raw_entity else "")
                if not is_error
                else (
                    f"HA 报告的作用对象超出白名单（{', '.join(unexpected_targets)}），需家长复核"
                    if unexpected_targets
                    else f"HA MCP 工具返回错误：{clean_tool}"
                )
            ),
            requires_parent_proposal=False,
            data=result_data,
        )
        self._record_audit(actor, res)
        return res
