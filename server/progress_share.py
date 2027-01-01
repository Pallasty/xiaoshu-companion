"""Upgrade-only parent interaction. No operation here can approve a request."""
from fastapi import Body, HTTPException, Request
from fastapi.responses import JSONResponse

from .task_broker import call, member_call
from .freehand_sessions import _SID


def register_share(router, runtime, authorize):
    @router.post('/freehand/desktop-link')
    async def desktop_link(request: Request, data: dict = Body(...)):
        grant = authorize(request, node=True)
        member = runtime.verify_advanced_token(grant)
        if not member or data != {'action':'request'}:
            raise HTTPException(400, 'link_request_required')
        client = runtime.freehand_sessions
        try:
            result = await member_call(runtime, grant, call, client.path, 'link')
        except (ValueError, OSError):
            raise HTTPException(409, 'link_unavailable') from None
        authorize(request, node=True)
        if (runtime.verify_advanced_token(grant) != member or client is not runtime.freehand_sessions
                or not isinstance(result, dict) or set(result) != {'digits'}):
            raise HTTPException(409, 'link_changed')
        return JSONResponse(result, headers={'Cache-Control':'no-store'})

    @router.post('/freehand/current')
    async def suggest_current(request: Request, data: dict = Body(...)):
        grant = authorize(request, node=True)
        member = runtime.verify_advanced_token(grant)
        client = runtime.freehand_sessions
        sid = data.get('sid')
        if set(data) != {'sid'} or not isinstance(sid, str) or not _SID.fullmatch(sid):
            raise HTTPException(400, 'single_reference_required')
        original = client.focus.get(member)
        if not member or (original and original.sid != sid):
            raise HTTPException(409, 'selection_changed')
        try:
            queued = await member_call(runtime, grant, call, client.path, 'suggest', sid=sid)
        except (ValueError, OSError):
            raise HTTPException(409, 'handoff_unavailable') from None
        authorize(request, node=True)
        if (runtime.verify_advanced_token(grant) != member or runtime.freehand_sessions is not client
                or client.focus.get(member) is not original or queued != 'queued'):
            raise HTTPException(409, 'selection_changed')
        return JSONResponse({'queued': True}, headers={'Cache-Control':'no-store'})

    @router.post('/freehand/share')
    async def share(request: Request, data: dict = Body(...)):
        grant = authorize(request, node=True)
        owner = runtime.verify_advanced_token(grant)
        action = data.get('action')
        if action not in ('start', 'offer', 'join', 'check', 'stop') or set(data) != (
                {'action', 'sid'} if action == 'offer' else {'action'}):
            raise HTTPException(400, 'invalid_request')
        client = runtime.freehand_sessions
        ref = client.focus.get(owner)
        if action == 'start' and owner:
            # Only the exact desktop choice; no list, title or history read.
            try:
                picked = await member_call(runtime, grant, call, client.path, 'selected')
            except (ValueError, OSError):
                raise HTTPException(409, 'desktop_selection_required') from None
            authorize(request, node=True)
            if (runtime.verify_advanced_token(grant) != owner or runtime.freehand_sessions is not client
                    or client.focus.get(owner) is not ref or (ref and ref.sid != picked['id'])):
                raise HTTPException(409, 'focus_changed')
            if not ref:
                client.focus.set(owner, picked)
                ref = client.focus.get(owner)
            data = {'sid': picked['id']}
            action = 'offer'
        if not owner or not ref or (action == 'offer' and data['sid'] != ref.sid):
            raise HTTPException(409, 'focus_changed')
        selection = client.selection(owner)
        try:
            result = await member_call(runtime, grant, call, client.path, 'share', action=action,
                                       sid=ref.sid, selection=selection)
        except (ValueError, OSError):
            raise HTTPException(409, 'share_unavailable') from None
        authorize(request, node=True)
        if (runtime.verify_advanced_token(grant) != owner or runtime.freehand_sessions is not client
                or client.focus.get(owner) is not ref):
            raise HTTPException(409, 'focus_changed')
        if 'seconds' in result:
            result['seconds'] = min(result['seconds'], max(0, int(ref.expires - client.focus.now())))
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})
