"""Host-side, single-process handoff for one-shot speech segments.

One coordinator per household. Call synchronously on its owning event loop;
never accept connection handles, leases, trust or authorization from a client.
A successful dispatch reserves exactly one send. No audio/text is retained here.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import get_ident

from .satellite_hub import ReplyRouteResult, SatelliteHub, SatelliteRecord, SpeechLease


class Playback(StrEnum):
    READY = 'ready'
    PAUSED = 'paused'
    DISPATCHED = 'dispatched'
    PLAYED = 'played'
    CANCELLED = 'cancelled'
    UNKNOWN = 'unknown'


@dataclass
class _Segment:
    lease: SpeechLease
    private: bool
    state: Playback = Playback.READY


class SpeechHandoff:
    """In-memory ledger. A full ledger refuses new segments rather than evicting IDs."""

    def __init__(self, *, ttl_s: float = 15, capacity: int = 4096,
                 clock: Callable[[], float] = time.monotonic, hub: SatelliteHub | None = None) -> None:
        if not math.isfinite(ttl_s) or ttl_s < 1 or type(capacity) is not int or capacity < 1:
            raise ValueError('invalid speech ledger limits')
        self._thread = get_ident()
        self._capacity = capacity
        self._clock = hub.lease_clock if hub is not None else clock
        self._now = self._clock()
        if not math.isfinite(self._now):
            raise ValueError('invalid initial clock')
        # Sample once per synchronous operation, including the hub's lease checks.
        self._ttl_s = ttl_s
        self._hub = hub if hub is not None else SatelliteHub(default_lease_ttl_s=ttl_s, clock=lambda: self._now)
        self._active: dict[str, _Segment] = {}
        self._ended: dict[str, Playback] = {}

    def _tick(self) -> None:
        if get_ident() != self._thread:
            raise RuntimeError('speech coordinator must run on the owner thread')
        now = self._clock()
        if not math.isfinite(now) or now < self._now:
            raise ValueError('invalid monotonic clock')
        self._now = now
        for item in list(self._active.values()):
            if item.lease.is_expired(now):
                self._stop(item)

    def _finish(self, item: _Segment, state: Playback) -> None:
        self._hub.release_speech_lease(lease_id=item.lease.lease_id)
        del self._active[item.lease.turn_id]
        self._ended[item.lease.turn_id] = state

    def _stop(self, item: _Segment) -> None:
        # A cancelled send may already have reached a speaker.
        self._finish(item, Playback.UNKNOWN if item.state == Playback.DISPATCHED
                     else Playback.CANCELLED)

    def _lost(self, body_id: str) -> None:
        for item in list(self._active.values()):
            if item.lease.body_id != body_id or item.state == Playback.PAUSED:
                continue
            if not item.private and item.state == Playback.READY:
                self._hub.release_speech_lease(lease_id=item.lease.lease_id)
                item.state = Playback.PAUSED
            else:
                self._stop(item)

    def connect(self, *, body_id: str, kind: str, room: str,
                member: str | None = None, dnd: bool = False,
                idle_screensaver: bool = False) -> SatelliteRecord:
        """Register a trusted host binding. Re-registering fences old callbacks."""
        self._tick()
        connection = self._hub.register_satellite(
            body_id=body_id, kind=kind, room=room, dnd=dnd,
            trust_tier='member_terminal' if member else 'public_living_room',
            bound_member_id=member,
            idle_screensaver=idle_screensaver,
        )
        self._lost(connection.body_id)
        return connection

    def _current(self, connection: SatelliteRecord) -> bool:
        # Object identity distinguishes reconnects even with an identical fake clock.
        return self._hub.get_satellite(connection.body_id) is connection

    def disconnect(self, connection: SatelliteRecord) -> bool:
        self._tick()
        if not self._current(connection):
            return False
        self._lost(connection.body_id)
        return self._hub.unregister_satellite(connection.body_id)

    def _available(self, target: SatelliteRecord, old: SpeechLease | None = None) -> bool:
        if not self._current(target) or target.dnd:
            return False
        # Preflight before releasing any old owner. Never let same-body renewal
        # in the lower-level hub change a turn_id in place.
        for lease in self._hub.list_active_leases():
            if lease is old:
                continue
            if lease.body_id == target.body_id or lease.room == target.room:
                return False
            if lease.member_id and lease.member_id == target.bound_member_id:
                return False
        return True

    def start(self, segment_id: str, target: SatelliteRecord, *, private: bool) -> SpeechLease | None:
        """Use a stable, household-unique opaque ID per segment, not per attempt."""
        self._tick()
        if (not segment_id or segment_id.strip() != segment_id or type(private) is not bool
                or segment_id in self._active or segment_id in self._ended
                or len(self._active) + len(self._ended) >= self._capacity
                or (private and not target.bound_member_id) or not self._available(target)):
            return None
        lease = self._hub.acquire_speech_lease(target.body_id, turn_id=segment_id, ttl_s=self._ttl_s).lease
        if lease is not None:
            self._active[segment_id] = _Segment(lease, private)
        return lease

    def _owner(self, ticket: SpeechLease) -> _Segment | None:
        item = self._active.get(ticket.turn_id)
        return item if item and item.lease is ticket else None

    def handoff(self, ticket: SpeechLease, target: SatelliteRecord) -> SpeechLease | None:
        """Explicit host choice, before send only. Neither renew nor inherit private grants."""
        self._tick()
        item = self._owner(ticket)
        if (not item or item.private or item.state == Playback.DISPATCHED
                or ticket.member_id != target.bound_member_id
                or not self._available(target, ticket)):
            return None
        remaining = ticket.expires_at - self._now
        if remaining < 0.5:  # hub minimum TTL; never extend the original deadline
            return None
        self._hub.release_speech_lease(lease_id=ticket.lease_id)
        item.state = Playback.PAUSED
        lease = self._hub.acquire_speech_lease(
            target.body_id, turn_id=ticket.turn_id, ttl_s=remaining,
        ).lease
        if lease is not None:
            item.lease = lease
            item.state = Playback.READY
        return lease

    def dispatch(self, ticket: SpeechLease, text: str, *, private_authorized: bool = False
                 ) -> ReplyRouteResult | None:
        """Last synchronous check before enqueue. Recheck private authority at this boundary."""
        self._tick()
        item = self._owner(ticket)
        if not item or item.state != Playback.READY:
            return None
        if item.private and private_authorized is not True:
            self._stop(item)
            return None
        route = self._hub.route_reply(
            initiating_body_id=ticket.body_id, lease_id=ticket.lease_id,
            reply_text=text, member_id=ticket.member_id, contains_personal_memory=item.private,
        )
        if not route.ok:
            self._stop(item)
            return None
        item.state = Playback.DISPATCHED
        return route

    def played(self, connection: SatelliteRecord, segment_id: str, lease_id: str) -> bool:
        """Only a matching playback-completed event, not transport acceptance."""
        self._tick()
        item = self._active.get(segment_id)
        if (not item or item.state != Playback.DISPATCHED or not self._current(connection)
                or item.lease.body_id != connection.body_id or item.lease.lease_id != lease_id):
            return False
        self._finish(item, Playback.PLAYED)
        return True

    def stop(self, ticket: SpeechLease) -> bool:
        """Host-authorized stop or uncertain transport; host must also stop actual playback."""
        self._tick()
        item = self._owner(ticket)
        if not item:
            return False
        self._stop(item)
        return True

    def status(self, segment_id: str) -> Playback | None:
        self._tick()
        item = self._active.get(segment_id)
        return item.state if item else self._ended.get(segment_id)
