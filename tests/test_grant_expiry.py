"""Synthetic expiry at commit boundaries. No live model, microphone or household."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import WebSocket

from server import app as api
from server.cloud_agent import HostToolExecutor
from server.session_kernel import CallState
from test_presence_continuity import confirm, home, probe, turn, unlock

# The shared home fixture normally replaces this pipeline, not just synthesis.
REAL_TTS = api._stream_tts_reply


@pytest.mark.parametrize('expire_at', ['never', 'lookup', 'speech', 'terminal', 'replay'])
def test_no_new_input_required_to_relock(home, monkeypatch, expire_at):
    """Fork from the same saved preference; do not send a ping to trigger expiry."""
    session = home.session
    monkeypatch.setattr(api.RUNTIME.controls, 'family_daily_mode', False)
    monkeypatch.setattr(api.RUNTIME.controls, 'onkyo_l1_enabled', False)
    probe(home)
    assert turn(home)['decision'] == 'memory_pending'
    assert confirm(home, unlock(home)['history_token'])
    assert session.authorized()

    original_lookup = api.personal_answer
    original_finish = api._finish_turn_scope
    original_send = api._send_json
    archive = Mock(return_value=1)
    monkeypatch.setattr(api, '_record_turn_summary', archive)

    async def lookup(*args, **kwargs):
        result = await original_lookup(*args, **kwargs)
        assert '科学' in result[0]
        if expire_at == 'lookup':
            session.private_until = 0
        return result

    async def synthesize(*args, **kwargs):
        if expire_at in ('speech', 'replay'):
            session.private_until = 0
        return b'synthetic', 1

    async def send(ws, msg):
        await original_send(ws, msg)
        if msg['type'] == 'turn_done' and expire_at == 'terminal':
            session.private_until = 0

    async def finish(ws, *args, **kwargs):
        try:
            await original_finish(ws, *args, **kwargs)
        finally:
            await ws.send_json({'type': 'fixture_end'})

    monkeypatch.setattr(api, 'personal_answer', lookup)
    monkeypatch.setattr(api, '_stream_tts_reply', REAL_TTS)
    monkeypatch.setattr(api.RUNTIME.tts, 'synthesize', synthesize)
    monkeypatch.setattr(api, '_send_json', send)
    monkeypatch.setattr(api, '_finish_turn_scope', finish)
    replay = expire_at == 'replay'
    home.ws.send_json({'type': 'replay_tts' if replay else 'text_turn', 'text': '我喜欢什么'})
    events = []
    while (msg := home.ws.receive_json())['type'] != 'fixture_end':
        assert msg['type'] != 'error'
        events.append(msg)
    kinds = [m['type'] for m in events]
    assert kinds.count('personal_access') == int(expire_at != 'never')
    assert all(m['enabled'] is False for m in events if m['type'] == 'personal_access')
    assert kinds.count('turn_done') == int(not replay)
    if replay:
        assert events[-1]['type'] == 'state' and events[-1]['state'] == 'idle'
    assert kinds.count('assistant_text') == int(expire_at not in ('lookup', 'replay'))
    assert kinds.count('audio_chunk') == int(expire_at in ('never', 'terminal'))
    assert archive.call_count == int(expire_at in ('never', 'terminal'))
    assert session.authorized() == (expire_at == 'never')
    if expire_at != 'never':
        assert not session.history and not session.history_token and not session.last_reply


@pytest.mark.parametrize('at', ['before', 'during'])
def test_grant_expiry_stops_tool_dispatch_or_settlement(monkeypatch, at):
    s = api.SessionRecord('s', member_id='child', private_member='child',
                          private_until=time.monotonic() + 60)
    executor = HostToolExecutor(ab=None, store=None, home_gateway=None, member_id='child',
                                member_role='child', turn=s.turn, owns_turn=s.owns)

    async def result():
        s.private_until = 0
        return {'ok': True}, 'ok'

    status = AsyncMock(side_effect=result)
    monkeypatch.setattr(executor, '_tool_home_status', status)
    if at == 'before':
        s.private_until = 0
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(executor.execute('home_status', {}, call_id='once'))
    assert not s.turn.active
    assert status.await_count == int(at == 'during')
    assert s.turn.state('once') == (CallState.UNKNOWN if at == 'during' else None)


def test_expired_admin_grant_revokes_stream_between_delta_and_audio(monkeypatch):
    monkeypatch.setattr(api.RUNTIME, 'advanced_tokens', {})
    grant, _ = api.RUNTIME.issue_advanced_token('dad')
    session = api.SessionRecord('s', member_id='dad', admin_header=grant)
    ws = Mock(spec=WebSocket)
    events = []

    async def send(msg):
        events.append(msg['type'])
        if msg['type'] == 'assistant_delta':
            api.RUNTIME.revoke_advanced_token(grant)

    async def run():
        pipeline = api._StreamingTtsPipeline(ws, session, 0)
        await pipeline.enqueue_sentence('合成回答。')
        await pipeline.finish()
        pipeline.cancel()
        await api._finish_turn_scope(ws, session, session.turn)

    ws.send_json = send
    monkeypatch.setattr(api.RUNTIME.tts, 'synthesize', AsyncMock(return_value=(b'fake', 1)))
    asyncio.run(run())
    assert events == ['state', 'assistant_delta', 'personal_access', 'turn_done']
    assert not session.admin_header and not session.turn.active


@pytest.mark.parametrize('when', ['before', 'during'])
def test_expired_turn_cannot_finish_or_clear_replacement(when):
    session = api.SessionRecord('s', member_id='child', private_member='child')
    old = session.turn
    events = []

    def replace():
        session.advance_turn()
        session.last_reply = 'new'

    async def send(msg):
        events.append(msg['type'])
        replace()

    ws = Mock(spec=WebSocket)
    ws.send_json = send
    if when == 'before':
        replace()
    asyncio.run(api._finish_turn_scope(ws, session, old))
    assert events == (['personal_access'] if when == 'during' else [])
    assert session.last_reply == 'new' and session.turn.active
