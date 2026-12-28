"""Two independent WS grants; no home network or desktop agent."""
from unittest.mock import Mock

import pytest

from server.app import _stream_tts_reply as REAL_TTS
from tests.test_daily_readonly_role_workflows import admin, collect, connection, env, text_turn  # noqa: F401


def request(ws, action, token, **kw):
    ws.send_json(dict(type='status_relay', action=action, advanced_token=token, **kw))
    ws.send_json({'type':'ping'})
    replies = collect(ws, ('pong',))[:-1]
    assert len(replies) == 1
    return replies[0]


def ready(env, ws, token):
    ws.send_json(dict(type='hello', playback_receipts=1))
    collect(ws, ('member_prefs',))
    return request(ws, 'receive', token)


def test_one_freehand_read_only_target_speaks_and_code_is_spent(env, monkeypatch):
    from server import app as api
    sessions = Mock(return_value=[])
    monkeypatch.setattr(env.rt.freehand_sessions, 'sessions', sessions)
    a,b = admin(env)[0],admin(env)[0]
    with env.client, connection(env,kind='desktop') as src, connection(env) as dst:
        offer = ready(env, dst, b)
        assert 'code' in offer
        assert request(src,'pair',a,code=offer['code'])['status']=='paired'
        events = text_turn(src, '检查 Freehand 任务进度', advanced_token=a)
        assert any(e.get('status')=='transferred' for e in events)
        incoming = collect(dst)
        assert any(e.get('decision')=='status_relay' and 'Freehand' in e['text'] for e in incoming)
        assert all(a not in str(e) and b not in str(e) for e in incoming)
        sessions.assert_called_once()
        assert api._stream_tts_reply.await_count==1
        assert api._stream_tts_reply.await_args.args[1].body_id=='phone-test1234'
        assert request(src,'pair',a,code=offer['code'])['status']=='unavailable'


@pytest.mark.parametrize('failure',['same_grant','revoked','switch','cancel','muted','wrong_member'])
def test_invalid_pair_never_forwards(env, failure):
    a,b = admin(env)[0],admin(env)[0]
    with env.client, connection(env,kind='desktop') as src, connection(env) as dst:
        offer=ready(env,dst,b)
        if failure=='same_grant': a=b
        if failure=='revoked': env.rt.revoke_advanced_token(b)
        if failure=='switch':
            dst.send_json(dict(type='set_member',member_id='child'))
            collect(dst, ('member_updated',))
        if failure=='cancel': request(dst,'cancel',b)
        if failure=='muted':
            dst.send_json(dict(type='broadcast_preferences',muted=True))
            dst.send_json(dict(type='ping'));collect(dst,('pong',))
        if failure=='wrong_member': a=env.rt.issue_advanced_token('child')[0]
        assert request(src,'pair',a,code=offer['code'])['status']=='unavailable'


def test_revoke_after_pair_keeps_home_reply_local(env):
    a,b = admin(env)[0],admin(env)[0]
    with env.client, connection(env,kind='desktop') as src, connection(env) as dst:
        offer=ready(env,dst,b)
        assert request(src,'pair',a,code=offer['code'])['status']=='paired'
        env.rt.revoke_advanced_token(b)
        ev=text_turn(src,'家里有哪些设备？',advanced_token=a)
        assert any(e.get('status')=='unavailable' for e in ev)
        dst.send_json(dict(type='ping'))
        assert dst.receive_json()['type']=='pong'
        env.inventory.assert_awaited_once()


def test_shared_pad_not_a_destination(env):
    with env.client, connection(env,kind='pad') as ws:
        assert ready(env,ws,admin(env)[0])['status']=='unavailable'


@pytest.mark.parametrize('outcome',['playback_ended','playback_aborted'])
def test_only_unsent_suffix_after_prefix_receipt(env,monkeypatch,outcome):
    import asyncio
    from threading import Event
    from server import app as api
    release=Event()
    async def synth(text, **kw):
        if text=='第二段。':
            assert await asyncio.to_thread(release.wait, 5)
        return b'synthetic',1
    monkeypatch.setattr(api,'_stream_tts_reply',REAL_TTS)
    monkeypatch.setattr(api,'split_sentences_for_tts',lambda text,**kw: ['第二段。'] if text=='第二段。' else ['第一段。','第二段。'])
    monkeypatch.setattr(env.rt.tts,'synthesize',synth)
    a,b=admin(env)[0],admin(env)[0]
    with env.client, connection(env,kind='desktop') as src, connection(env) as dst:
        offer=ready(env,dst,b)
        src.send_json(dict(type='hello', playback_receipts=1))
        collect(src, ('member_prefs',))
        src.send_json(dict(type='text_turn',text='家里有哪些设备？',advanced_token=a))
        first=collect(src,('audio_chunk','turn_done'))[-1]
        assert first.get('text')=='第一段。'
        assert request(src,'pair',a,code=offer['code'])['status']=='paired'
        release.set()
        src.send_json({**first,'type':outcome})
        terminal = collect(src)
        assert not [e for e in terminal if e['type']=='audio_chunk']
        assert any(e.get('status')==('transferred' if outcome=='playback_ended' else 'unavailable') for e in terminal),terminal
        if outcome=='playback_ended':
            ev=collect(dst)
            assert [e['text'] for e in ev if e['type']=='audio_chunk']==['第二段。']
            assert [e['text'] for e in ev if e['type']=='assistant_text']==['第二段。']
        else:
            dst.send_json(dict(type='ping'))
            assert dst.receive_json()['type']=='pong'
        env.inventory.assert_awaited_once()


def test_stale_output_never_closes_replacement_turn():
    import asyncio
    from unittest.mock import AsyncMock
    from server import app as api
    from server.status_relay import Relay
    dst = api.SessionRecord(session_id='replacement',socket=AsyncMock())
    pair = Relay(dst, 'synthetic')
    old = dst.turn
    dst.advance_turn()
    asyncio.run(api._relay_output(pair,old,'old reply',{'home_status'}))
    assert dst.owns(dst.turn)
    dst.socket.send_json.assert_not_called()


def test_closed_target_does_not_transfer_to_replacement(env):
    a,b=admin(env)[0],admin(env)[0]
    with env.client, connection(env,kind='desktop') as src:
        with connection(env) as dst:
            code=ready(env,dst,b)['code']
        with connection(env):
            assert request(src,'pair',a,code=code)['status']=='unavailable'


def test_expiry_rejects_code_without_waiting_for_timer(env):
    with env.client, connection(env,kind='desktop') as src, connection(env) as dst:
        code=ready(env,dst,admin(env)[0])['code']
        target=next(s for s in env.rt.sessions.values() if s.socket and s.relay)
        target.relay.expires=0
        assert request(src,'pair',admin(env)[0],code=code)['status']=='unavailable'
