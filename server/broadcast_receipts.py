"""Bounded, text-free receipts. A socket write is not a playback confirmation."""
import time
from dataclasses import dataclass


@dataclass
class Destination:
    connection: object | None
    status: str = 'pending'


class BroadcastReceipts:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.rows: dict[str, tuple[float, dict[str, Destination]]] = {}

    def start(self, bid: str, targets: dict[str, object | None]) -> None:
        if len(self.rows) >= 256:
            self.rows.pop(next(iter(self.rows)))
        self.rows[bid] = (self.clock() + 45, {
            body: Destination(key, 'pending' if key is not None else 'unknown')
            for body, key in targets.items()
        })

    def _get(self, bid: str) -> dict[str, Destination] | None:
        row = self.rows.get(bid)
        if not row:
            return None
        deadline, destinations = row
        if self.clock() >= deadline:
            for item in destinations.values():
                if item.status == 'pending':
                    item.status = 'unknown'
        return destinations

    def finish(self, bid: str, body: str, key: object, status: str) -> None:
        if status not in ('played', 'displayed', 'aborted', 'muted', 'unknown'):
            return
        item = (self._get(bid) or {}).get(body)
        if item and item.connection is key and item.status == 'pending':
            item.status = status

    def disconnect(self, key: object) -> None:
        for _, targets in self.rows.values():
            for item in targets.values():
                if item.connection is key and item.status == 'pending':
                    item.status = 'unknown'

    def report(self, bid: str) -> dict[str, str] | None:
        targets = self._get(bid)
        if targets is None:
            return None
        return {body: item.status for body, item in targets.items()}
