"""Explicit parent-only host operations, separate from model tools and L0 access."""
from __future__ import annotations

import asyncio
import secrets
import time

import httpx
from fastapi import APIRouter, Body, HTTPException, Request


class Confirmations:
    """Short-lived, single-use binding to grant, operation, target and exact text."""
    def __init__(self):
        self.pending = {}

    def prepare(self, grant: str, action: tuple) -> dict:
        now = time.monotonic()
        self.pending = {k: v for k, v in self.pending.items() if v[0] > now and v[1] != grant}
        ticket = secrets.token_urlsafe(24)
        self.pending[ticket] = (now + 45, grant, action)
        return {'ticket': ticket, 'expires_in_s': 45}

    def consume(self, grant: str, action: tuple, data: dict) -> None:
        ticket = str(data.get('ticket', ''))
        entry = self.pending.get(ticket)
        if not entry or entry[0] <= time.monotonic() or entry[1:] != (grant, action) or data.get('confirm') is not True:
            raise HTTPException(409, 'confirmation_required')
        del self.pending[ticket]


def build_operations(runtime, resolve_admin, member_policy) -> APIRouter:
    router = APIRouter(prefix='/api/parent')
    tickets = Confirmations()

    def authorize(request: Request, *, node=False) -> str:
        grant = request.headers.get('X-Advanced-Token', '')
        member = resolve_admin(runtime.verify_advanced_token(grant))
        if not member or (node and not member.effective_agent_policy()['allow_node_tasks']):
            raise HTTPException(403, 'parent_grant_required')
        return grant

    def send_enabled(grant: str) -> bool:
        member = resolve_admin(runtime.verify_advanced_token(grant))
        return bool(member and runtime.freehand_sessions.can_send() and member_policy(
            member.member_id, member.display_name, member.role)['desktop_agent_enabled'])

    @router.get('/freehand/sessions')
    async def sessions(request: Request):
        authorize(request, node=True)
        fh = runtime.freehand_sessions
        rows = await asyncio.to_thread(fh.sessions)
        authorize(request, node=True)
        return {'sessions': rows, 'can_send': send_enabled(request.headers.get('X-Advanced-Token', ''))}

    @router.get('/freehand/sessions/{sid}')
    async def history(request: Request, sid: str, before: int = 0):
        authorize(request, node=True)
        try:
            result = await asyncio.to_thread(runtime.freehand_sessions.history, sid, before)
        except (OSError, ValueError):
            raise HTTPException(404, 'history_unavailable') from None
        authorize(request, node=True)
        return result

    def message_action(sid: str, data: dict, grant: str) -> tuple:
        text = data.get('text')
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000 or text.lstrip().startswith(('/', '!')):
            raise HTTPException(400, 'plain_message_required')
        fh = runtime.freehand_sessions
        if not send_enabled(grant):
            raise HTTPException(409, 'daemon_unavailable')
        try:
            fh.session_info(sid)
        except (ValueError, OSError):
            raise HTTPException(404, 'session_unavailable') from None
        return ('message', sid, text.strip())

    @router.post('/freehand/sessions/{sid}/message/prepare')
    async def prepare_message(request: Request, sid: str, data: dict = Body(...)):
        grant = authorize(request, node=True)
        return tickets.prepare(grant, message_action(sid, data, grant))

    @router.post('/freehand/sessions/{sid}/message')
    async def message(request: Request, sid: str, data: dict = Body(...)):
        grant = authorize(request, node=True)
        action = message_action(sid, data, grant)
        tickets.consume(grant, action, data)
        try:
            result = await runtime.freehand_sessions.send(sid, action[2])
        except (httpx.HTTPError, ValueError, OSError):
            result = 'unknown'
        return {'result': result}

    def reboot_action() -> tuple:
        device = runtime.home_gateway.internet_router
        if not device.allow_reboot:
            raise HTTPException(403, 'reboot_disabled')
        if int(runtime.store.get_setting('router_reboot_until', '0')) > time.time():
            raise HTTPException(409, 'reboot_cooldown')
        return ('reboot', device.target)

    @router.post('/router/reboot/prepare')
    async def prepare_reboot(request: Request):
        return tickets.prepare(authorize(request), reboot_action())

    @router.post('/router/reboot')
    async def reboot(request: Request, data: dict = Body(...)):
        tickets.consume(authorize(request), reboot_action(), data)
        # Persist before SSH: a lost connection is NOT proof of failure.
        runtime.store.set_setting('router_reboot_until', str(int(time.time()) + 300))
        result = await runtime.home_gateway.internet_router.reboot()
        return {'result': result}

    return router
