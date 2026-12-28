"""One-shot, in-memory pairing. No chat, audio or tool arguments in the ticket."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import secrets
import time
from typing import Any


@dataclass(eq=False, repr=False)
class Relay:
    receiver: Any
    receiver_token: str
    code: str = field(default_factory=lambda: secrets.token_hex(5))
    expires: float = field(default_factory=lambda: time.monotonic() + 90)
    sender: Any = None
    sender_token: str = ''
    consumed: bool = False
    timer: asyncio.TimerHandle | None = None

    def cancel(self):
        if self.timer:
            self.timer.cancel()
        for client in (self.sender, self.receiver):
            if client and client.relay is self:
                client.relay = None

    def current(self, eligible):
        return (time.monotonic() < self.expires and self.receiver.relay is self
                and not self.receiver.socket.state.broadcast_muted
                and eligible(self.receiver, self.receiver_token)
                and (self.sender is None or (self.sender.relay is self
                     and self.sender.member_id == self.receiver.member_id
                     and eligible(self.sender, self.sender_token))))


def idle(client):
    return (not (client.active_task and not client.active_task.done())
            and client.state in ('idle', 'stopped')
            and not (client.playback and client.playback.state.value == 'dispatched'))


def configure(clients, client, msg, eligible):
    response = {'type': 'status_relay', 'status': 'unavailable'}
    token = msg.get('advanced_token')
    action = msg.get('action')
    if action == 'cancel':
        if client.relay:
            client.relay.cancel()
        return dict(response, status='cancelled')
    if not isinstance(token, str) or not eligible(client, token):
        return response
    if action == 'receive' and idle(client) and client.playback_receipts:
        if client.relay:
            client.relay.cancel()
        pair = Relay(client, token)
        client.relay = pair
        pair.timer = asyncio.get_running_loop().call_later(90, pair.cancel)
        return dict(response, status='ready', code=pair.code)
    code = msg.get('code')
    if action != 'pair' or not isinstance(code, str) or len(code) != 10 or not code.isascii():
        return response
    for other in clients:
        pair = other.relay
        if (not pair or other is client or pair.sender or pair.receiver is not other
                or client.member_id != other.member_id or token == pair.receiver_token
                or not secrets.compare_digest(pair.code, code) or not idle(other)
                or not pair.current(eligible)):
            continue
        if client.relay:
            client.relay.cancel()
        pair.sender, pair.sender_token = client, token
        client.relay = pair
        return dict(response, status='paired')
    return response
