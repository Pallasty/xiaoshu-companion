"""Synchronous, single-event-loop lifetime and dispatch ledger for one turn binding."""

from __future__ import annotations

from enum import StrEnum


class CallState(StrEnum):
    ISSUED = "issued"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


class TurnScope:
    """One revocable session/member/turn binding; never reopen or reuse an instance.

    No I/O, task scheduling, tool arguments or results. The host remains responsible
    for authorization. All transitions must run on the owning event loop.
    """

    def __init__(self, session_id: str, member_id: str, turn_id: int) -> None:
        self.session_id = session_id
        self.member_id = member_id
        self.turn_id = turn_id
        self._open = True
        self._calls: dict[str, CallState] = {}

    @property
    def active(self) -> bool:
        return self._open

    def state(self, call_id: str) -> CallState | None:
        """Return the current or terminal receipt without exposing the ledger."""
        return self._calls.get(call_id)

    def issue(self, call_id: str) -> bool:
        """Reserve a unique host dispatch ID, not an authorization grant."""
        if not self._open or not call_id.strip() or call_id in self._calls:
            return False
        self._calls[call_id] = CallState.ISSUED
        return True

    def claim(self, call_id: str) -> bool:
        """Consume a reservation once, immediately before entering host dispatch."""
        if not self._open or self.state(call_id) != CallState.ISSUED:
            return False
        self._calls[call_id] = CallState.CLAIMED
        return True

    def settle(self, call_id: str, *, confirmed: bool) -> bool:
        """Accept exactly one host outcome; unconfirmed does not mean safe to retry."""
        if not self._open or self.state(call_id) != CallState.CLAIMED:
            return False
        self._calls[call_id] = CallState.COMPLETED if confirmed else CallState.UNKNOWN
        return True

    def close(self) -> None:
        """Revoke pending dispatches before asking the host to cancel work."""
        if not self._open:
            return
        self._open = False
        for call_id, state in self._calls.items():
            if state == CallState.ISSUED:
                self._calls[call_id] = CallState.CANCELLED
            elif state == CallState.CLAIMED:
                self._calls[call_id] = CallState.UNKNOWN
