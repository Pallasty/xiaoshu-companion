"""Wave 3C: Multi-Terminal Satellite Hub (PAL-inspired + AB `embodiment_lease` / `event_spine` aligned).

Core responsibilities:
1. Satellite Registry: tracks `BodyId`, `kind ∈ {pad, phone, desktop, esp32_box}`,
   `room`, `trust_tier ∈ {public_living_room, member_terminal}`, `idle_screensaver`,
   `online`, and `dnd` state.
2. Single-Point Speech Lease (`SpeechLease`): prevents multi-device race/echo in the
   same room or for the same member by locking replies strictly to the initiating
   `body_id`, with TTL expiry and explicit release.
3. Parent-Authorized Household Broadcast (`HouseholdBroadcast`): fans out restricted
   household events ("开饭了" / doorbell / timers) to online satellites, honoring DND/quiet
   rooms and waking idle photo-frame screensavers, with a SHA-256 hash-chained `event_spine`.
4. Public Room Hard Isolation: `esp32_box` and `public_living_room` satellites are
   permanently locked to T0 public domain — zero personal memory, zero personal history,
   and zero L2 control ever leaves this hub toward them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from .ab_bridge import allowed_scopes_for, is_valid_family_scope

VALID_SATELLITE_KINDS = frozenset({"pad", "phone", "desktop", "esp32_box"})
VALID_TRUST_TIERS = frozenset({"public_living_room", "member_terminal"})
ALLOWED_BROADCAST_CATEGORIES = frozenset(
    {"meal_ready", "doorbell", "timer_reminder", "family_notice", "emergency_alert"}
)

# Payload keys that must NEVER be delivered to T0 public satellites.
PRIVATE_PAYLOAD_KEYS = frozenset(
    {
        "personal_memories",
        "member_memories",
        "member_history",
        "personal_history",
        "private_context",
        "parent_memories",
        "l2_actions",
        "l2_proposal",
    }
)

_BODY_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$")
_ROOM_RE = re.compile(r"^[a-zA-Z0-9_\u4e00-\u9fff-]{1,48}$")


@dataclass(frozen=True)
class SatelliteRecord:
    body_id: str
    kind: str  # "pad" | "phone" | "desktop" | "esp32_box"
    room: str
    trust_tier: str  # "public_living_room" | "member_terminal"
    idle_screensaver: bool = False
    online: bool = True
    dnd: bool = False
    bound_member_id: str | None = None
    last_seen_ts: float = 0.0

    @property
    def is_public_domain(self) -> bool:
        return self.kind == "esp32_box" or self.trust_tier == "public_living_room"

    @property
    def memory_domain(self) -> str:
        return "T0_public" if self.is_public_domain else "member_scoped"

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "kind": self.kind,
            "room": self.room,
            "trust_tier": self.trust_tier,
            "memory_domain": self.memory_domain,
            "is_public_domain": self.is_public_domain,
            "idle_screensaver": self.idle_screensaver,
            "online": self.online,
            "dnd": self.dnd,
            "bound_member_id": self.bound_member_id,
            "last_seen_ts": self.last_seen_ts,
        }


@dataclass(frozen=True)
class SpeechLease:
    lease_id: str
    body_id: str
    room: str
    member_id: str | None
    turn_id: str
    acquired_at: float
    expires_at: float
    ttl_s: float

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def to_ab_lease_dict(self) -> dict[str, Any]:
        """Serialize to an Agent-Bridge `embodiment_lease`-aligned descriptor."""
        return {
            "lease_id": self.lease_id,
            "body_id": self.body_id,
            "room": self.room,
            "member_id": self.member_id,
            "turn_id": self.turn_id,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "ttl_s": self.ttl_s,
        }


@dataclass(frozen=True)
class SpeechLeaseDecision:
    acquired: bool
    lease: SpeechLease | None
    reason: str
    holder_body_id: str | None = None
    renewed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquired": self.acquired,
            "lease": self.lease.to_ab_lease_dict() if self.lease else None,
            "reason": self.reason,
            "holder_body_id": self.holder_body_id,
            "renewed": self.renewed,
        }


@dataclass(frozen=True)
class IsolationCheckResult:
    allowed: bool
    domain: str
    reason: str
    blocked_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "domain": self.domain,
            "reason": self.reason,
            "blocked_fields": list(self.blocked_fields),
        }


@dataclass(frozen=True)
class ReplyRouteResult:
    ok: bool
    target_body_ids: tuple[str, ...]
    lease_id: str
    reason: str
    reply_text: str = ""
    domain: str = "T0_public"
    blocked_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target_body_ids": list(self.target_body_ids),
            "lease_id": self.lease_id,
            "reason": self.reason,
            "reply_text": self.reply_text,
            "domain": self.domain,
            "blocked_fields": list(self.blocked_fields),
        }


@dataclass(frozen=True)
class BroadcastDelivery:
    body_id: str
    room: str
    kind: str
    wake_screensaver: bool
    message: str
    category: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "room": self.room,
            "kind": self.kind,
            "wake_screensaver": self.wake_screensaver,
            "message": self.message,
            "category": self.category,
        }


@dataclass(frozen=True)
class HouseholdBroadcast:
    broadcast_id: str
    ok: bool
    category: str
    message: str
    actor: str
    parent_authorized: bool
    reason: str
    deliveries: tuple[BroadcastDelivery, ...] = ()
    skipped_body_ids: tuple[str, ...] = ()
    woken_body_ids: tuple[str, ...] = ()
    event_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "broadcast_id": self.broadcast_id,
            "ok": self.ok,
            "category": self.category,
            "message": self.message,
            "actor": self.actor,
            "parent_authorized": self.parent_authorized,
            "reason": self.reason,
            "deliveries": [d.to_dict() for d in self.deliveries],
            "skipped_body_ids": list(self.skipped_body_ids),
            "woken_body_ids": list(self.woken_body_ids),
            "event_hash": self.event_hash,
        }


@dataclass(frozen=True)
class SatelliteEvent:
    seq: int
    ts: float
    event_type: str
    body_id: str
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "event_type": self.event_type,
            "body_id": self.body_id,
            "payload": dict(self.payload),
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
        }


class SatelliteHub:
    """Coordinates multi-terminal satellites, single-point speech leases, and household broadcasts."""

    def __init__(
        self,
        *,
        default_lease_ttl_s: float = 15.0,
        max_events: int = 200,
        clock: Callable[[], float] | None = None,
        lease_clock: Callable[[], float] | None = None,
    ) -> None:
        self.default_lease_ttl_s = max(1.0, float(default_lease_ttl_s))
        self._clock = clock or time.time
        # Keep event/heartbeat timestamps in wall time even for monotonic speech TTLs.
        self.lease_clock = lease_clock or self._clock
        self._satellites: dict[str, SatelliteRecord] = {}
        self._leases: dict[str, SpeechLease] = {}
        self._events: deque[SatelliteEvent] = deque(maxlen=max(10, int(max_events)))
        self._event_seq = 0
        self._last_event_hash = "0" * 64

    def _append_event(self, event_type: str, body_id: str, payload: dict[str, Any]) -> SatelliteEvent:
        self._event_seq += 1
        ts = self._clock()
        canonical = json.dumps(
            {
                "seq": self._event_seq,
                "ts": round(ts, 6),
                "event_type": event_type,
                "body_id": body_id,
                "payload": payload,
                "prev_hash": self._last_event_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        event_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ev = SatelliteEvent(
            seq=self._event_seq,
            ts=ts,
            event_type=event_type,
            body_id=body_id,
            payload=dict(payload),
            prev_hash=self._last_event_hash,
            event_hash=event_hash,
        )
        self._last_event_hash = event_hash
        self._events.append(ev)
        return ev

    # ------------------------------------------------------------------
    # Satellite Registry
    # ------------------------------------------------------------------
    def register_satellite(
        self,
        *,
        body_id: str,
        kind: str,
        room: str,
        trust_tier: str = "public_living_room",
        idle_screensaver: bool = False,
        online: bool = True,
        dnd: bool = False,
        bound_member_id: str | None = None,
    ) -> SatelliteRecord:
        clean_id = (body_id or "").strip()
        if not _BODY_ID_RE.fullmatch(clean_id):
            raise ValueError(f"非法 body_id：{body_id!r}")

        clean_kind = (kind or "").strip().lower()
        if clean_kind not in VALID_SATELLITE_KINDS:
            raise ValueError(f"不支持的卫星类型：{kind!r}（仅允许 {sorted(VALID_SATELLITE_KINDS)}）")

        clean_room = (room or "").strip().lower()
        if not _ROOM_RE.fullmatch(clean_room):
            raise ValueError(f"非法房间标识：{room!r}")

        clean_tier = (trust_tier or "").strip().lower()
        if clean_tier not in VALID_TRUST_TIERS:
            raise ValueError(f"不支持的信任等级：{trust_tier!r}")

        # Hard invariant: esp32_box is ALWAYS locked to public_living_room / T0 public domain
        enforced_tier = "public_living_room" if clean_kind == "esp32_box" else clean_tier
        enforced_member = (
            None
            if enforced_tier == "public_living_room"
            else ((bound_member_id or "").strip() or None)
        )

        rec = SatelliteRecord(
            body_id=clean_id,
            kind=clean_kind,
            room=clean_room,
            trust_tier=enforced_tier,
            idle_screensaver=bool(idle_screensaver),
            online=bool(online),
            dnd=bool(dnd),
            bound_member_id=enforced_member,
            last_seen_ts=self._clock(),
        )
        self._satellites[clean_id] = rec
        self._append_event(
            "satellite.registered",
            clean_id,
            {
                "kind": rec.kind,
                "room": rec.room,
                "trust_tier": rec.trust_tier,
                "downgraded_to_public": enforced_tier != clean_tier,
            },
        )
        return rec

    def unregister_satellite(self, body_id: str) -> bool:
        clean_id = (body_id or "").strip()
        if clean_id not in self._satellites:
            return False
        del self._satellites[clean_id]
        # Release any speech leases held by this terminal
        for lid in [k for k, v in self._leases.items() if v.body_id == clean_id]:
            del self._leases[lid]
        self._append_event("satellite.unregistered", clean_id, {})
        return True

    def heartbeat(
        self,
        body_id: str,
        *,
        online: bool = True,
        idle_screensaver: bool | None = None,
        dnd: bool | None = None,
    ) -> SatelliteRecord | None:
        rec = self._satellites.get((body_id or "").strip())
        if rec is None:
            return None
        updated = replace(
            rec,
            online=bool(online),
            idle_screensaver=rec.idle_screensaver if idle_screensaver is None else bool(idle_screensaver),
            dnd=rec.dnd if dnd is None else bool(dnd),
            last_seen_ts=self._clock(),
        )
        self._satellites[updated.body_id] = updated
        return updated

    def set_room_dnd(self, room: str, dnd: bool) -> list[str]:
        clean_room = (room or "").strip().lower()
        affected: list[str] = []
        for bid, rec in list(self._satellites.items()):
            if rec.room == clean_room:
                self._satellites[bid] = replace(rec, dnd=bool(dnd))
                affected.append(bid)
        return affected

    def get_satellite(self, body_id: str) -> SatelliteRecord | None:
        return self._satellites.get((body_id or "").strip())

    def list_satellites(
        self, *, online_only: bool = False, room: str | None = None
    ) -> list[SatelliteRecord]:
        clean_room = (room or "").strip().lower() if room else None
        out: list[SatelliteRecord] = []
        for rec in self._satellites.values():
            if online_only and not rec.online:
                continue
            if clean_room and rec.room != clean_room:
                continue
            out.append(rec)
        return out

    # ------------------------------------------------------------------
    # Single-Point Speech Lease (aligned with AB `embodiment_lease`)
    # ------------------------------------------------------------------
    def _prune_expired_leases(self) -> int:
        now = self.lease_clock()
        expired = [lid for lid, lease in self._leases.items() if lease.is_expired(now)]
        for lid in expired:
            lease = self._leases.pop(lid)
            self._append_event(
                "speech_lease.expired",
                lease.body_id,
                {"lease_id": lease.lease_id, "room": lease.room, "member_id": lease.member_id},
            )
        return len(expired)

    def acquire_speech_lease(
        self,
        body_id: str,
        *,
        turn_id: str = "",
        member_id: str | None = None,
        ttl_s: float | None = None,
    ) -> SpeechLeaseDecision:
        """Acquire exclusive single-point speech ownership for `body_id`."""
        self._prune_expired_leases()
        clean_id = (body_id or "").strip()
        sat = self._satellites.get(clean_id)
        if sat is None:
            return SpeechLeaseDecision(
                acquired=False, lease=None, reason="satellite_not_registered"
            )
        if not sat.online:
            return SpeechLeaseDecision(
                acquired=False, lease=None, reason="satellite_offline"
            )

        clean_member = None if sat.is_public_domain else ((member_id or "").strip() or sat.bound_member_id)
        effective_ttl = max(0.5, float(self.default_lease_ttl_s if ttl_s is None else ttl_s))
        now = self.lease_clock()

        # Check room conflict and member conflict against other terminals
        existing_same_body: SpeechLease | None = None
        for active in self._leases.values():
            if active.body_id == clean_id:
                existing_same_body = active
                continue
            if active.room == sat.room:
                return SpeechLeaseDecision(
                    acquired=False,
                    lease=None,
                    reason="room_lease_held",
                    holder_body_id=active.body_id,
                )
            if clean_member and active.member_id and active.member_id == clean_member:
                return SpeechLeaseDecision(
                    acquired=False,
                    lease=None,
                    reason="member_lease_held",
                    holder_body_id=active.body_id,
                )

        if existing_same_body is not None:
            renewed = replace(
                existing_same_body,
                turn_id=turn_id or existing_same_body.turn_id,
                member_id=clean_member,
                expires_at=now + effective_ttl,
                ttl_s=effective_ttl,
            )
            self._leases[renewed.lease_id] = renewed
            self._append_event(
                "speech_lease.renewed",
                clean_id,
                {"lease_id": renewed.lease_id, "room": sat.room, "ttl_s": effective_ttl},
            )
            return SpeechLeaseDecision(
                acquired=True,
                lease=renewed,
                reason="renewed",
                holder_body_id=clean_id,
                renewed=True,
            )

        lease = SpeechLease(
            lease_id=f"lease_{uuid.uuid4().hex[:12]}",
            body_id=clean_id,
            room=sat.room,
            member_id=clean_member,
            turn_id=turn_id or f"turn_{uuid.uuid4().hex[:8]}",
            acquired_at=now,
            expires_at=now + effective_ttl,
            ttl_s=effective_ttl,
        )
        self._leases[lease.lease_id] = lease
        self._append_event(
            "speech_lease.acquired",
            clean_id,
            {
                "lease_id": lease.lease_id,
                "room": lease.room,
                "member_id": lease.member_id,
                "ttl_s": effective_ttl,
            },
        )
        return SpeechLeaseDecision(
            acquired=True,
            lease=lease,
            reason="acquired",
            holder_body_id=clean_id,
        )

    def release_speech_lease(
        self, *, lease_id: str | None = None, body_id: str | None = None
    ) -> bool:
        """Explicitly release a speech lease by `lease_id` or `body_id`."""
        self._prune_expired_leases()
        if lease_id:
            lease = self._leases.pop(lease_id.strip(), None)
            if lease is None:
                return False
            self._append_event(
                "speech_lease.released",
                lease.body_id,
                {"lease_id": lease.lease_id, "room": lease.room},
            )
            return True

        if body_id:
            clean_id = body_id.strip()
            removed = [lid for lid, l in self._leases.items() if l.body_id == clean_id]
            for lid in removed:
                lease = self._leases.pop(lid)
                self._append_event(
                    "speech_lease.released",
                    lease.body_id,
                    {"lease_id": lease.lease_id, "room": lease.room},
                )
            return bool(removed)

        return False

    def list_active_leases(
        self, *, room: str | None = None, member_id: str | None = None, body_id: str | None = None
    ) -> list[SpeechLease]:
        self._prune_expired_leases()
        out: list[SpeechLease] = []
        for lease in self._leases.values():
            if room and lease.room != room.strip().lower():
                continue
            if member_id and lease.member_id != member_id.strip():
                continue
            if body_id and lease.body_id != body_id.strip():
                continue
            out.append(lease)
        return out

    # ------------------------------------------------------------------
    # Public Room Hard Isolation (T0 Public Domain Lock)
    # ------------------------------------------------------------------
    def allowed_memory_scopes_for_satellite(
        self,
        body_id: str,
        *,
        member_id: str | None = None,
        member_role: str = "child",
    ) -> list[str]:
        """Return readable AB `family:*` scopes for a satellite.

        `esp32_box` and `public_living_room` satellites are locked to T0 public domain
        and ALWAYS return `[]` (zero personal or family-member memory scopes).
        """
        sat = self._satellites.get((body_id or "").strip())
        if sat is None or sat.is_public_domain:
            return []
        target_member = (member_id or "").strip() or (sat.bound_member_id or "")
        if not target_member:
            return []
        # Prevent cross-member memory access on a bound personal terminal
        if sat.bound_member_id and target_member != sat.bound_member_id:
            return []
        return allowed_scopes_for(target_member, member_role)

    def check_satellite_isolation(
        self,
        body_id: str,
        *,
        memory_scopes: Iterable[str] | None = None,
        contains_personal_memory: bool = False,
        personal_history: Iterable[Any] | None = None,
        action_tier: str = "L0",
    ) -> IsolationCheckResult:
        """Deterministically validate whether a payload/action is permitted on `body_id`."""
        sat = self._satellites.get((body_id or "").strip())
        if sat is None:
            return IsolationCheckResult(
                allowed=False,
                domain="unknown",
                reason="satellite_not_registered",
                blocked_fields=("satellite",),
            )

        clean_tier = (action_tier or "L0").strip().upper()
        scopes = [str(s).strip() for s in (memory_scopes or []) if str(s).strip()]
        has_history = bool(list(personal_history or []))

        if sat.is_public_domain:
            blocked: list[str] = []
            if contains_personal_memory:
                blocked.append("personal_memory")
            if has_history:
                blocked.append("personal_history")
            for sc in scopes:
                if sc.startswith("family:member:") or sc == "family:parent" or not is_valid_family_scope(sc):
                    blocked.append(f"scope:{sc}")
                elif sc == "family:shared":
                    # T0 public domain does not expose private family store scopes either
                    blocked.append(f"scope:{sc}")
            if clean_tier == "L2":
                blocked.append("action_tier:L2")

            if blocked:
                return IsolationCheckResult(
                    allowed=False,
                    domain="T0_public",
                    reason="public_domain_isolation_violation",
                    blocked_fields=tuple(blocked),
                )
            return IsolationCheckResult(
                allowed=True,
                domain="T0_public",
                reason="ok",
            )

        # Member terminal: L2 still never allowed for direct execution
        if clean_tier == "L2":
            return IsolationCheckResult(
                allowed=False,
                domain="member_scoped",
                reason="l2_requires_parent_proposal",
                blocked_fields=("action_tier:L2",),
            )

        return IsolationCheckResult(
            allowed=True,
            domain="member_scoped",
            reason="ok",
        )

    def sanitize_payload_for_satellite(
        self, body_id: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        """Strip any forbidden personal memory/history/L2 keys before emitting to a T0 public satellite."""
        sat = self._satellites.get((body_id or "").strip())
        if sat is None or not sat.is_public_domain:
            return dict(payload), []
        sanitized: dict[str, Any] = {}
        stripped: list[str] = []
        for k, v in payload.items():
            if k in PRIVATE_PAYLOAD_KEYS:
                stripped.append(k)
                continue
            sanitized[k] = v
        sanitized["memory_domain"] = "T0_public"
        return sanitized, stripped

    def route_reply(
        self,
        *,
        initiating_body_id: str,
        lease_id: str,
        reply_text: str,
        member_id: str | None = None,
        contains_personal_memory: bool = False,
        memory_scopes: Iterable[str] | None = None,
        personal_history: Iterable[Any] | None = None,
        action_tier: str = "L0",
    ) -> ReplyRouteResult:
        """Route a reply STRICTLY back to `initiating_body_id` under an active `SpeechLease`."""
        self._prune_expired_leases()
        clean_id = (initiating_body_id or "").strip()
        sat = self._satellites.get(clean_id)
        if sat is None or not sat.online:
            return ReplyRouteResult(
                ok=False,
                target_body_ids=(),
                lease_id=lease_id,
                reason="satellite_unavailable",
            )

        lease = self._leases.get((lease_id or "").strip())
        if lease is None:
            return ReplyRouteResult(
                ok=False,
                target_body_ids=(),
                lease_id=lease_id,
                reason="lease_missing_or_expired",
                domain=sat.memory_domain,
            )
        if lease.body_id != clean_id:
            return ReplyRouteResult(
                ok=False,
                target_body_ids=(),
                lease_id=lease_id,
                reason="lease_owner_mismatch",
                domain=sat.memory_domain,
            )

        # Prevent cross-member reply delivery on a bound terminal
        if sat.bound_member_id and member_id and member_id.strip() != sat.bound_member_id:
            return ReplyRouteResult(
                ok=False,
                target_body_ids=(),
                lease_id=lease_id,
                reason="bound_member_mismatch",
                domain=sat.memory_domain,
                blocked_fields=("member_id",),
            )

        iso = self.check_satellite_isolation(
            clean_id,
            memory_scopes=memory_scopes,
            contains_personal_memory=contains_personal_memory,
            personal_history=personal_history,
            action_tier=action_tier,
        )
        if not iso.allowed:
            self._append_event(
                "reply.blocked_isolation",
                clean_id,
                {"lease_id": lease.lease_id, "blocked_fields": list(iso.blocked_fields)},
            )
            return ReplyRouteResult(
                ok=False,
                target_body_ids=(),
                lease_id=lease.lease_id,
                reason=iso.reason,
                domain=iso.domain,
                blocked_fields=iso.blocked_fields,
            )

        self._append_event(
            "reply.routed",
            clean_id,
            {"lease_id": lease.lease_id, "room": sat.room, "domain": iso.domain},
        )
        return ReplyRouteResult(
            ok=True,
            target_body_ids=(clean_id,),
            lease_id=lease.lease_id,
            reason="ok",
            reply_text=reply_text,
            domain=iso.domain,
        )

    # ------------------------------------------------------------------
    # Parent-Authorized Household Broadcast
    # ------------------------------------------------------------------
    def broadcast(
        self,
        *,
        category: str,
        message: str,
        actor: str = "parent",
        parent_authorized: bool = False,
        target_rooms: Iterable[str] | None = None,
        target_body_ids: Iterable[str] | None = None,
        quiet_rooms: Iterable[str] | None = None,
        muted_body_ids: frozenset[str] = frozenset(),
        override_dnd: bool = False,
        contains_personal_memory: bool = False,
    ) -> HouseholdBroadcast:
        """Fan out a parent-authorized household announcement to online satellites."""
        bid = f"bcast_{uuid.uuid4().hex[:12]}"
        clean_cat = (category or "").strip().lower()
        clean_msg = (message or "").strip()

        if not parent_authorized:
            return HouseholdBroadcast(
                broadcast_id=bid,
                ok=False,
                category=clean_cat,
                message=clean_msg,
                actor=actor,
                parent_authorized=False,
                reason="parent_authorization_required",
            )

        if clean_cat not in ALLOWED_BROADCAST_CATEGORIES:
            return HouseholdBroadcast(
                broadcast_id=bid,
                ok=False,
                category=clean_cat,
                message=clean_msg,
                actor=actor,
                parent_authorized=True,
                reason=f"unsupported_broadcast_category:{clean_cat}",
            )

        if not clean_msg:
            return HouseholdBroadcast(
                broadcast_id=bid,
                ok=False,
                category=clean_cat,
                message="",
                actor=actor,
                parent_authorized=True,
                reason="empty_message",
            )

        if contains_personal_memory:
            return HouseholdBroadcast(
                broadcast_id=bid,
                ok=False,
                category=clean_cat,
                message=clean_msg,
                actor=actor,
                parent_authorized=True,
                reason="personal_memory_forbidden_in_broadcast",
            )

        room_filter = {r.strip().lower() for r in (target_rooms or []) if str(r).strip()}
        id_filter = {b.strip() for b in (target_body_ids or []) if str(b).strip()}
        quiet_set = {r.strip().lower() for r in (quiet_rooms or []) if str(r).strip()}
        allow_dnd_override = bool(override_dnd and clean_cat == "emergency_alert")

        deliveries: list[BroadcastDelivery] = []
        skipped: list[str] = []
        woken: list[str] = []

        for sat in self._satellites.values():
            if id_filter and sat.body_id not in id_filter:
                continue
            if room_filter and sat.room not in room_filter:
                continue
            if not sat.online:
                skipped.append(sat.body_id)
                continue
            if (sat.dnd or sat.room in quiet_set or sat.body_id in muted_body_ids) and not allow_dnd_override:
                skipped.append(sat.body_id)
                continue

            wake = bool(sat.idle_screensaver)
            if wake:
                self._satellites[sat.body_id] = replace(sat, idle_screensaver=False)
                woken.append(sat.body_id)

            deliveries.append(
                BroadcastDelivery(
                    body_id=sat.body_id,
                    room=sat.room,
                    kind=sat.kind,
                    wake_screensaver=wake,
                    message=clean_msg,
                    category=clean_cat,
                )
            )

        ev = self._append_event(
            "household.broadcast",
            "hub",
            {
                "broadcast_id": bid,
                "category": clean_cat,
                "actor": actor,
                "delivered": [d.body_id for d in deliveries],
                "skipped": skipped,
                "woken": woken,
            },
        )
        return HouseholdBroadcast(
            broadcast_id=bid,
            ok=True,
            category=clean_cat,
            message=clean_msg,
            actor=actor,
            parent_authorized=True,
            reason="ok",
            deliveries=tuple(deliveries),
            skipped_body_ids=tuple(skipped),
            woken_body_ids=tuple(woken),
            event_hash=ev.event_hash,
        )

    # ------------------------------------------------------------------
    # Event Spine & Read-Only Snapshot
    # ------------------------------------------------------------------
    def get_event_spine(self, *, limit: int = 50) -> list[SatelliteEvent]:
        items = list(self._events)
        return items[-max(1, int(limit)) :]

    def verify_event_spine(self) -> bool:
        """Verify SHA-256 hash chain integrity across retained event_spine entries."""
        events = list(self._events)
        for idx, ev in enumerate(events):
            if idx > 0 and ev.prev_hash != events[idx - 1].event_hash:
                return False
            canonical = json.dumps(
                {
                    "seq": ev.seq,
                    "ts": round(ev.ts, 6),
                    "event_type": ev.event_type,
                    "body_id": ev.body_id,
                    "payload": ev.payload,
                    "prev_hash": ev.prev_hash,
                },
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != ev.event_hash:
                return False
        return True

    def snapshot(self) -> dict[str, Any]:
        """Read-only projection aligned with AB `embodiment_snapshot` / `event_spine_snapshot`."""
        self._prune_expired_leases()
        return {
            "satellites": [s.to_dict() for s in self._satellites.values()],
            "active_leases": [l.to_ab_lease_dict() for l in self._leases.values()],
            "event_count": self._event_seq,
            "last_event_hash": self._last_event_hash,
            "event_spine_valid": self.verify_event_spine(),
        }
