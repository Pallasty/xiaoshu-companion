"""WS adapter: one SpeechHandoff dispatch per turn, not per TTS chunk."""
from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable
from typing import Any

from .satellite_hub import SatelliteRecord
from .session_kernel import TurnScope
from .speech_handoff import Playback, SpeechHandoff


class TurnPlayback:
    """All transitions run on the socket's event loop. Never store media or text."""

    def __init__(self, owner: SpeechHandoff, target: SatelliteRecord, turn: TurnScope,
                 *, private: bool, receipts: bool, timeout_s: float,
                 on_timeout: Callable[[str], None]) -> None:
        self.turn = turn
        self.target = target
        self.private = private
        self.receipts = receipts
        self.playback_id = secrets.token_hex(16)
        self._owner = owner
        self._ticket = owner.start(self.playback_id, target, private=private)
        self._timer: asyncio.TimerHandle | None = None
        self._pending: set[str] = set()
        self._sealed = False
        self._finished = asyncio.Event()
        self.state = Playback.CANCELLED
        if self._ticket is None:
            return
        # The host checked the grant synchronously immediately before admission.
        # Route metadata only; content stays on the initiating socket.
        if not owner.dispatch(self._ticket, '', private_authorized=private):
            owner.stop(self._ticket)
            return
        self.state = Playback.DISPATCHED
        self._timer = asyncio.get_running_loop().call_later(timeout_s, self._expire, on_timeout)

    def _expire(self, notify: Callable[[str], None]) -> None:
        if self.state == Playback.DISPATCHED:
            self.abort()
            if self.receipts:
                notify(self.playback_id)

    def prepare(self, payload: dict[str, Any]) -> bool:
        """Call once immediately before each send. A refused turn stays refused."""
        if self._sealed or self.state != Playback.DISPATCHED:
            return False
        if self._owner.status(self.playback_id) != Playback.DISPATCHED:
            self.abort()
            return False
        if self.receipts:
            chunk = secrets.token_hex(16)
            self._pending.add(chunk)
            payload.update(playback_id=self.playback_id, chunk_id=chunk)
        return True

    def receive(self, msg: dict[str, Any]) -> None:
        # No client-supplied lookup of a session, member, body or lease.
        chunk = msg.get('chunk_id')
        if (self.state != Playback.DISPATCHED or not self.receipts
                or type(msg.get('turn_id')) is not int or msg['turn_id'] != self.turn.turn_id
                or msg.get('playback_id') != self.playback_id
                or not isinstance(chunk, str) or chunk not in self._pending):
            return
        if msg.get('type') == 'playback_aborted':
            self.abort()
        elif msg.get('type') == 'playback_ended':
            self._pending.remove(chunk)
            self._settle()

    @property
    def sealed(self) -> bool:
        return self._sealed

    def seal(self) -> None:
        """No more chunks; early natural ends are valid but cannot release early."""
        self._sealed = True
        if not self.receipts:
            self.abort()  # legacy transport success does not establish playback
        else:
            self._settle()

    def _settle(self) -> None:
        if not self._sealed or self._pending or self.state != Playback.DISPATCHED:
            return
        assert self._ticket is not None
        if not self._owner.played(self.target, self.playback_id, self._ticket.lease_id):
            self.abort()
            return
        self.state = Playback.PLAYED
        self._release()

    def abort(self) -> None:
        if self.state == Playback.DISPATCHED:
            assert self._ticket is not None
            self._owner.stop(self._ticket)
            self.state = Playback.UNKNOWN
            self._release()

    async def wait_played(self) -> bool:
        if self.state == Playback.DISPATCHED:
            await self._finished.wait()  # bounded by the existing playback deadline
        return self.state == Playback.PLAYED

    def _release(self) -> None:
        self._finished.set()
        self._pending.clear()
        if self._timer:
            self._timer.cancel()
            self._timer = None
