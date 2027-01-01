"""Explicit parent-only host operations, separate from model tools and L0 access."""
from __future__ import annotations

import asyncio
import hashlib
import secrets
import time

import httpx
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse

from .task_broker import HeartbeatClient, TaskClient, member_call


def _confirmation_time():
    # Suspending the host must not extend a pending confirmation.
    if hasattr(time, 'CLOCK_BOOTTIME'):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic()


class Confirmations:
    """Short-lived, single-use binding to grant, operation, target and exact text."""
    def __init__(self):
        self.pending = {}

    def prepare(self, grant: str, action: tuple) -> dict:
        now = _confirmation_time()
        self.pending = {k: v for k, v in self.pending.items() if v[0] > now and v[1] != grant}
        ticket = secrets.token_urlsafe(24)
        self.pending[ticket] = (now + 45, grant, action)
        return {'ticket': ticket, 'expires_in_s': 45}

    def consume(self, grant: str, action: tuple, data: dict) -> None:
        ticket = str(data.get('ticket', ''))
        entry = self.pending.get(ticket)
        if not entry or entry[0] <= _confirmation_time() or entry[1:] != (grant, action) or data.get('confirm') is not True:
            raise HTTPException(409, 'confirmation_required')
        del self.pending[ticket]


def build_operations(runtime, resolve_admin, member_policy, can_access_freehand) -> APIRouter:
    router = APIRouter(prefix='/api/parent')
    tickets = Confirmations()

    def authorize(request: Request, *, node=False) -> str:
        grant = request.headers.get('X-Advanced-Token', '')
        member = resolve_admin(runtime.verify_advanced_token(grant))
        if not member or (node and not can_access_freehand(member)):
            raise HTTPException(403, 'parent_grant_required')
        return grant

    def send_enabled(grant: str, *, rehearsal=False) -> bool:
        member = resolve_admin(runtime.verify_advanced_token(grant))
        fh = runtime.freehand_sessions
        enabled = getattr(fh, 'rehearsal', False) if rehearsal else fh.can_send()
        return bool(member and enabled and member_policy(
            member.member_id, member.display_name, member.role)['desktop_agent_enabled'])

    @router.get('/freehand/binding')
    async def binding(request: Request):
        grant = authorize(request, node=True)
        client = runtime.freehand_sessions
        if not isinstance(client, TaskClient):
            return {'independent': False}
        # Only an explicitly requested binding can attach a fresh generation.
        try:
            current = TaskClient()
        except RuntimeError:
            raise HTTPException(503, 'broker_unavailable') from None
        if current.heartbeat_only != client.heartbeat_only:
            raise HTTPException(503, 'broker_mode_changed')
        if current.path != client.path:
            client.focus.reset()
            runtime.freehand_sessions = client = current
        owner = runtime.verify_advanced_token(grant)
        return {'independent': True, 'reference': client.reference(owner, grant.strip()), 'member': owner,
                'heartbeat_only': client.heartbeat_only}

    @router.get('/freehand/heartbeat/binding')
    async def heartbeat_binding(request: Request):
        grant = authorize(request, node=True)
        owner = runtime.verify_advanced_token(grant)
        if not owner or not HeartbeatClient.enabled(runtime.freehand_sessions):
            raise HTTPException(503, 'heartbeat_unavailable')
        try:
            current = HeartbeatClient(runtime.freehand_sessions)
        except RuntimeError:
            raise HTTPException(503, 'heartbeat_unavailable') from None
        if runtime.heartbeat_client is None or runtime.heartbeat_client.path != current.path:
            runtime.heartbeat_client = current
        return {'member': owner, 'reference': current.reference(owner, grant.strip())}

    @router.post('/freehand/heartbeat')
    async def heartbeat(request: Request, data: dict = Body(...)):
        # Explicit action, not a prefetched GET: the operator grant permits just one read.
        grant = authorize(request, node=True)
        tasks = runtime.freehand_sessions
        separate = HeartbeatClient.enabled(tasks)
        client = runtime.heartbeat_client if separate else tasks
        owner = runtime.verify_advanced_token(grant)
        if (not isinstance(client, (TaskClient, HeartbeatClient)) or not client.heartbeat_only or not owner
                or data != {'reference': client.reference(owner, grant.strip())}):
            raise HTTPException(409, 'heartbeat_binding_changed')
        try:
            if separate:
                result = await asyncio.to_thread(client.bound, owner, grant.strip(), client.checked_read)
                if runtime.heartbeat_client is not client:
                    raise ValueError('heartbeat changed')
            else:
                result = await member_call(runtime, grant, client.heartbeat)
        except (OSError, ValueError):
            raise HTTPException(503, 'heartbeat_unavailable') from None
        authorize(request, node=True)
        if runtime.verify_advanced_token(grant) != owner:
            raise HTTPException(403, 'parent_grant_required')
        return result

    @router.get('/freehand/sessions')
    async def sessions(request: Request):
        grant = authorize(request, node=True)
        fh = runtime.freehand_sessions
        try:
            rows = await member_call(runtime, grant, fh.sessions)
        except (OSError, ValueError):
            authorize(request, node=True)
            raise HTTPException(503, 'sessions_unavailable') from None
        grant = authorize(request, node=True)
        member = runtime.verify_advanced_token(grant)
        focus = fh.focus.get(member)
        # The current allowlist and list window take precedence over a saved reference.
        visible = next((row['id'] for row in rows if focus and row['id'] == focus.sid), None)
        return {'sessions': rows, 'can_send': send_enabled(grant), 'focus': visible,
                'can_rehearse': send_enabled(grant, rehearsal=True) and any(r.get('can_rehearse') is True for r in rows),
                'focus_unavailable': bool(focus and not visible)}

    @router.post('/freehand/focus')
    async def focus_session(request: Request, data: dict = Body(...)):
        grant = authorize(request, node=True)
        member = runtime.verify_advanced_token(grant)
        fh = runtime.freehand_sessions
        current = fh.focus.get(member)
        if set(data) == {'clear'} and isinstance(data['clear'], str):
            if current and current.sid != data['clear']:
                raise HTTPException(409, 'selection_changed')
            fh.focus.end(member, 'cancelled')
            return {'sid': None}
        if set(data) != {'sid'} or not isinstance(data['sid'], str):
            raise HTTPException(400, 'session_required')
        try:
            info = await member_call(runtime, grant, fh.session_info, data['sid'])
        except (OSError, ValueError):
            raise HTTPException(404, 'session_unavailable') from None
        authorize(request, node=True)
        if fh.focus.get(member) is not current:
            raise HTTPException(409, 'selection_changed')
        fh.focus.set(member, info)
        return {'sid': info['id'], 'expires_in_s': fh.focus.ttl}

    @router.get('/freehand/sessions/{sid}')
    async def history(request: Request, sid: str, before: int = 0):
        grant = authorize(request, node=True)
        try:
            result = await member_call(runtime, grant, runtime.freehand_sessions.history, sid, before)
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
        return ('message', sid, text.strip(), fh.focus.get(runtime.verify_advanced_token(grant)))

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

    def rehearsal_action(request, sid, data):
        grant = authorize(request, node=True)
        if not send_enabled(grant, rehearsal=True):
            raise HTTPException(403, 'rehearsal_disabled')
        text = data.get('text')
        if (not isinstance(text, str) or not 1 <= len(text) <= 2000 or text.strip() != text
                or text.startswith(('/', '!'))):
            raise HTTPException(400, 'plain_message_required')
        fh = runtime.freehand_sessions
        ref = fh.focus.get(runtime.verify_advanced_token(grant))
        return grant, ('freehand-rehearsal', sid, text, ref, fh.path)

    @router.post('/freehand/sessions/{sid}/rehearsal/prepare')
    async def prepare_simulation(request: Request, sid: str, data: dict = Body(...)):
        grant, action = rehearsal_action(request, sid, data)
        if set(data) != {'text'}:
            raise HTTPException(400, 'unexpected_fields')
        prepared = tickets.prepare(grant, action)
        ticket = prepared['ticket']
        try:
            result = await member_call(runtime, grant, runtime.freehand_sessions.simulate, 'prepare', sid, action[2], ticket)
            if (result != 'prepared' or (grant, action) != rehearsal_action(request, sid, data)
                    or ticket not in tickets.pending):
                raise HTTPException(409, 'rehearsal_changed')
        except (OSError, ValueError):
            tickets.pending.pop(ticket, None)
            raise HTTPException(409, 'rehearsal_unavailable') from None
        except BaseException:
            tickets.pending.pop(ticket, None)
            raise
        prepared['operation'] = hashlib.sha256(ticket.encode('ascii')).hexdigest()
        return prepared

    @router.get('/freehand/sessions/{sid}/receipts/{ref}')
    async def receipt(request: Request, sid: str, ref: str):
        grant = authorize(request, node=True)
        if not send_enabled(grant, rehearsal=True):
            raise HTTPException(403, 'rehearsal_disabled')
        try:
            result = await member_call(runtime, grant, runtime.freehand_sessions.receipt, sid, ref)
        except (OSError, ValueError):
            result = {'simulated': True, 'delivery': 'not_sent', 'sequence': None, 'state': 'unknown'}
        authorize(request, node=True)
        if not send_enabled(grant, rehearsal=True):
            raise HTTPException(403, 'rehearsal_disabled')
        return result

    @router.post('/freehand/sessions/{sid}/rehearsal')
    async def simulate(request: Request, sid: str, data: dict = Body(...)):
        grant, action = rehearsal_action(request, sid, data)
        if set(data) != {'ticket', 'text', 'confirm'}:
            raise HTTPException(400, 'unexpected_fields')
        tickets.consume(grant, action, data)
        try:
            result = await member_call(runtime, grant, runtime.freehand_sessions.simulate, 'simulate', sid, action[2], data['ticket'])
        except (OSError, ValueError):
            result = 'unknown'
        if (grant, action) != rehearsal_action(request, sid, data):
            raise HTTPException(409, 'rehearsal_changed')
        return {'result': result if result in ('simulated', 'rejected') else 'unknown', 'delivery': 'not_sent'}

    def router_action(request, rehearsal):
        grant = authorize(request)
        mid = runtime.verify_advanced_token(grant)
        if not mid or runtime.store.get_setting(f'privacy_lock:{mid}', '0') != '0':
            raise HTTPException(403, 'parent_grant_required')
        device = runtime.home_gateway.internet_router
        if rehearsal:
            endpoint = device.rehearsal_endpoint()
            if endpoint is None:
                raise HTTPException(409, 'rehearsal_unavailable')
            action = ('rehearsal', endpoint)
        else:
            if not device.allow_reboot:
                raise HTTPException(403, 'reboot_disabled')
            action = ('reboot', device.target)
        key = f'router_{action[0]}_until'
        if int(runtime.store.get_setting(key, '0')) > time.time():
            raise HTTPException(409, 'reboot_cooldown')
        return grant, action, key

    async def prepare(request, data, rehearsal):
        grant, action, _ = router_action(request, rehearsal)
        if data:
            raise HTTPException(400, 'unexpected_fields')
        reply = tickets.prepare(grant, action)
        if rehearsal:
            from . import router_executor as executor
            ticket = reply['ticket']
            endpoint = action[1]
            proposal = executor.request_id(ticket)
            try:
                if not await asyncio.to_thread(executor.propose, endpoint, proposal):
                    raise HTTPException(409, 'rehearsal_unavailable')
                current, bound, _ = router_action(request, True)
                if current != grant or bound != action or ticket not in tickets.pending:
                    raise HTTPException(409, 'rehearsal_changed')
            except BaseException:
                tickets.pending.pop(ticket, None)
                raise
            reply['reference'] = executor.reference(executor.generation(endpoint), proposal)
        return JSONResponse(reply, headers={'Cache-Control': 'no-store'})

    def confirm(request, data, rehearsal):
        grant, action, key = router_action(request, rehearsal)
        if set(data) - {'ticket', 'confirm'}:
            raise HTTPException(400, 'unexpected_fields')
        tickets.consume(grant, action, data)
        # Persist before dispatch: losing the connection is not proof of failure.
        runtime.store.set_setting(key, str(int(time.time()) + 300))
        return action

    @router.post('/router/reboot/prepare')
    async def prepare_reboot(request: Request, data: dict = Body(default_factory=dict)):
        return await prepare(request, data, False)

    @router.post('/router/reboot')
    async def reboot(request: Request, data: dict = Body(...)):
        confirm(request, data, False)
        result = await runtime.home_gateway.internet_router.reboot()
        return {'result': result}

    @router.post('/router/rehearsal/prepare')
    async def prepare_rehearsal(request: Request, data: dict = Body(...)):
        return await prepare(request, data, True)

    @router.post('/router/rehearsal')
    async def rehearsal(request: Request, data: dict = Body(...)):
        from .router_executor import request_id, submit
        _, endpoint = confirm(request, data, True)
        result = await asyncio.to_thread(submit, endpoint, request_id(data['ticket']))
        return {'result': result}

    return router
