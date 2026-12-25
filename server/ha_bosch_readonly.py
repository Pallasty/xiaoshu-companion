"""Wave 4A: Bosch Home Connect Strict L0 Read-Only Policy & Appliance Summarizer.

Safety invariants (fail-closed):
1. Bosch / Home Connect appliances (dishwasher, washer, dryer, oven, cooktop, hood,
   coffee maker, fridge) are STRICTLY L0 read-only in Xiaoshu.
2. Any attempt to execute a write/control action (L1/L2) against a Bosch appliance
   entity MUST be rejected before any network request is issued.
3. State summaries ONLY inspect explicitly allowlisted `sensor.*` and
   `binary_sensor.*` entities; non-allowlisted or control entities are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

BOSCH_APPLIANCE_KINDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "dishwasher": ("洗碗机", ("dishwasher", "洗碗机")),
    "washer": ("洗衣机", ("washer", "washing_machine", "洗衣机")),
    "dryer": ("烘干机", ("dryer", "干衣机", "烘干机")),
    "oven": ("烤箱", ("oven", "烤箱", "蒸烤箱")),
    "coffee_maker": ("咖啡机", ("coffee_maker", "coffeemaker", "咖啡机")),
    "fridge": ("冰箱", ("fridge", "refrigerator", "freezer", "冰箱")),
    "cooktop": ("灶具", ("cooktop", "hob", "灶具", "电磁炉")),
    "hood": ("油烟机", ("hood", "油烟机")),
}

_BOSCH_BRAND_TOKENS = ("bosch", "home_connect", "homeconnect", "bsh_", "博世")

_READ_ONLY_DOMAINS = frozenset({"sensor", "binary_sensor"})

_OP_STATE_LABELS: dict[str, str] = {
    "run": "运行中",
    "running": "运行中",
    "finished": "已完成",
    "ready": "待机就绪",
    "inactive": "已关闭",
    "off": "已关机",
    "pause": "已暂停",
    "paused": "已暂停",
    "delayedstart": "预约启动中",
    "delayed_start": "预约启动中",
    "actionrequired": "需要人工处理",
    "action_required": "需要人工处理",
    "aborting": "正在中止",
    "error": "故障告警",
}


def _extract_domain(entity_id: str) -> str:
    clean = (entity_id or "").strip().lower()
    if "." not in clean:
        return ""
    return clean.split(".", 1)[0]


def detect_bosch_appliance_kind(entity_id: str, friendly_name: str = "") -> str:
    """Return canonical appliance kind (e.g. 'dishwasher', 'oven') or '' if not matched."""
    eid = (entity_id or "").strip().lower()
    fname = (friendly_name or "").strip().lower()
    combined = f"{eid} {fname}"

    for kind, (_label, keywords) in BOSCH_APPLIANCE_KINDS.items():
        if any(kw in combined for kw in keywords):
            return kind
    return ""


def is_bosch_appliance_entity(entity_id: str, friendly_name: str = "") -> bool:
    """Return True if an entity represents a Bosch / Home Connect home appliance."""
    eid = (entity_id or "").strip().lower()
    fname = (friendly_name or "").strip().lower()
    combined = f"{eid} {fname}"
    if any(tok in combined for tok in _BOSCH_BRAND_TOKENS):
        return True
    return bool(detect_bosch_appliance_kind(eid, fname))


def is_bosch_read_only_safe(entity_id: str) -> bool:
    """Only `sensor` and `binary_sensor` entities are eligible for Bosch L0 reads."""
    return _extract_domain(entity_id) in _READ_ONLY_DOMAINS


def guard_bosch_action(
    entity_id: str,
    tier: str,
    friendly_name: str = "",
) -> tuple[bool, str]:
    """Fail-closed guard ensuring Bosch appliances NEVER accept L1/L2 write actions."""
    if not is_bosch_appliance_entity(entity_id, friendly_name):
        return True, "ok"
    if tier != "L0":
        return (
            False,
            f"博世/Home Connect 家电（{entity_id}）仅允许 L0 只读状态查询，禁止远程控制加热或水电设备",
        )
    if not is_bosch_read_only_safe(entity_id):
        return (
            False,
            f"博世家电实体 {entity_id} 非只读传感器域，已按安全策略拦截",
        )
    return True, "ok"


@dataclass(frozen=True)
class BoschApplianceSummary:
    appliance_kind: str
    label: str
    area: str
    operation_state: str
    progress_pct: str
    remaining_time: str
    door_state: str
    temperature: str
    entities: tuple[str, ...]
    spoken_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "appliance_kind": self.appliance_kind,
            "label": self.label,
            "area": self.area,
            "operation_state": self.operation_state,
            "progress_pct": self.progress_pct,
            "remaining_time": self.remaining_time,
            "door_state": self.door_state,
            "temperature": self.temperature,
            "entities": list(self.entities),
            "spoken_summary": self.spoken_summary,
        }


def _normalize_op_state(raw_state: str) -> str:
    key = re.sub(r"[^a-z0-9_]", "", (raw_state or "").strip().lower())
    return _OP_STATE_LABELS.get(key, (raw_state or "").strip())


def summarize_bosch_appliances(
    entities: Iterable[Any],
    allowed_entities: frozenset[str],
) -> list[BoschApplianceSummary]:
    """Build concise Chinese L0 status summaries for allowlisted Bosch appliances.

    Accepts any entity-like objects exposing `entity_id`, `domain`, `friendly_name`,
    `area`, `state`, and `attributes` (such as `HaEntityMeta`).
    """
    grouped: dict[tuple[str, str], dict[str, Any]] = {}

    for meta in entities:
        eid = str(getattr(meta, "entity_id", "") or "").strip().lower()
        if not eid or eid not in allowed_entities:
            continue
        if not is_bosch_read_only_safe(eid):
            continue
        fname = str(getattr(meta, "friendly_name", "") or "").strip()
        if not is_bosch_appliance_entity(eid, fname):
            continue

        kind = detect_bosch_appliance_kind(eid, fname) or "appliance"
        label = BOSCH_APPLIANCE_KINDS.get(kind, ("博世家电", ()))[0]
        area = str(getattr(meta, "area", "") or "").strip()
        state = str(getattr(meta, "state", "") or "").strip()
        attrs = getattr(meta, "attributes", None) or {}
        unit = str(attrs.get("unit_of_measurement") or "").strip()

        bucket = grouped.setdefault(
            (kind, area),
            {
                "label": label,
                "area": area,
                "operation_state": "",
                "progress_pct": "",
                "remaining_time": "",
                "door_state": "",
                "temperature": "",
                "entities": [],
            },
        )
        bucket["entities"].append(eid)

        if state.lower() in ("unknown", "unavailable", ""):
            continue

        key_text = f"{eid} {fname}".lower()
        if "operation_state" in key_text or "status" in key_text or "运行状态" in key_text:
            bucket["operation_state"] = _normalize_op_state(state)
        elif "progress" in key_text or "进度" in key_text or unit == "%":
            bucket["progress_pct"] = f"{state}%" if not state.endswith("%") else state
        elif "remaining" in key_text or "剩余" in key_text:
            bucket["remaining_time"] = f"{state}{unit}" if unit and not state.endswith(unit) else state
        elif "door" in key_text or "门" in key_text:
            low = state.lower()
            bucket["door_state"] = "已打开" if low in ("on", "open", "true") else "已关闭"
        elif "temp" in key_text or "温度" in key_text or unit in ("°C", "C", "℃"):
            bucket["temperature"] = f"{state}{unit or '°C'}"

    summaries: list[BoschApplianceSummary] = []
    for (kind, area), data in sorted(grouped.items()):
        parts: list[str] = []
        prefix = f"{area}{data['label']}" if area else data["label"]
        if data["operation_state"]:
            parts.append(data["operation_state"])
        if data["progress_pct"]:
            parts.append(f"进度 {data['progress_pct']}")
        if data["remaining_time"]:
            parts.append(f"剩余 {data['remaining_time']}")
        if data["temperature"]:
            parts.append(f"当前温度 {data['temperature']}")
        if data["door_state"]:
            parts.append(f"机门{data['door_state']}")

        spoken = f"{prefix}：{'，'.join(parts)}。" if parts else f"{prefix}：暂无可用状态。"
        summaries.append(
            BoschApplianceSummary(
                appliance_kind=kind,
                label=data["label"],
                area=area,
                operation_state=data["operation_state"],
                progress_pct=data["progress_pct"],
                remaining_time=data["remaining_time"],
                door_state=data["door_state"],
                temperature=data["temperature"],
                entities=tuple(sorted(data["entities"])),
                spoken_summary=spoken,
            )
        )
    return summaries
