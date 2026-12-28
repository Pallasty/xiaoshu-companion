"""Synthetic presence only. No stored frames, live family, TTS, model or cloud."""
from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from server import app as api
from server.ab_bridge import AbStatus, AgentBridgeAdapter
from server.household_store import HouseholdStore
from server.identity import FaceVault
from server.personal import personal_answer
from server.verified import publish_catalog

PIN = '123456'


@pytest.fixture
def home(tmp_path, monkeypatch):
    import numpy as np
    from collections import deque

    monkeypatch.setenv('HOME', str(tmp_path))
    runtime = api.RUNTIME
    monkeypatch.setattr(runtime.controls, "family_daily_mode", False)
    store = HouseholdStore(tmp_path / 'household.db')
    store.set_setting('advanced_passcode_hash', api._hash_advanced_passcode(PIN))
    ab = AgentBridgeAdapter(db_path=str(tmp_path / 'family.db'))
    asyncio.run(publish_catalog(ab))
    monkeypatch.setattr(ab, 'get_status', AsyncMock(return_value=AbStatus(True, 'test')))
    monkeypatch.setattr(runtime, 'store', store)
    monkeypatch.setattr(runtime, 'ab', ab)
    monkeypatch.setattr(runtime, 'bitemporal', None)
    monkeypatch.setattr(runtime, 'member_attempts', deque())
    monkeypatch.setattr(runtime.controls, 'voiceprint_enabled', True)
    monkeypatch.setattr(runtime.router, 'check_fast_llm_health', AsyncMock(return_value=True))
    monkeypatch.setattr(runtime.router, 'slow_reason', AsyncMock(side_effect=AssertionError('unexpected model')))
    monkeypatch.setattr(api, '_stream_tts_reply', AsyncMock())
    vault = FaceVault(store)
    axes = np.eye(128, dtype='<f4')
    for i, member in enumerate(('child', 'dad')):
        store.add_voiceprint(member, [0.1, 0.2])
        vault.enroll(member, [v / np.linalg.norm(v) for v in (axes[i]+.05*axes[j] for j in range(10,13))])
    cfg = SimpleNamespace(faces=[0], voice='child', text='记住我喜欢科学', store=store, ab=ab, vault=vault)
    monkeypatch.setattr(api, 'extract_vectors', lambda frame: [axes[i] for i in cfg.faces])
    monkeypatch.setattr(runtime.asr, 'transcribe', AsyncMock(side_effect=lambda *a, **kw:
                       SimpleNamespace(text=cfg.text, elapsed_ms=1, duration_s=1.0)))
    monkeypatch.setattr(runtime.speaker_id, 'identify', AsyncMock(side_effect=lambda *a, **kw:
                       SimpleNamespace(member_id=cfg.voice, matched=bool(cfg.voice), reason='uncertain')))
    client = TestClient(api.app)
    with client.websocket_connect('/ws/companion') as ws:
        cfg.session = runtime.sessions[ws.receive_json()['session_id']]
        cfg.ws = ws
        yield cfg


def probe(home):
    home.ws.send_json({'type':'identity','action':'probe','member_id':'child','consent':True,
                       'frames':[{'b64':base64.b64encode(b'frame').decode()}]})
    event = home.ws.receive_json()
    if event['type'] == 'personal_access':
        assert not event['enabled']
        event = home.ws.receive_json()
    assert event['type'] == 'identity_result'


def turn(home, text=None):
    home.ws.send_json({'type':'text_turn','text':text} if text else {'type':'audio_turn','audio_b64':'YQ=='})
    response = None
    while (ev := home.ws.receive_json())['type'] != 'turn_done':
        assert ev['type'] != 'error', ev
        if ev['type'] == 'assistant_text':
            response = ev
    return response


def unlock(home, pin=PIN):
    home.ws.send_json({'type':'unlock_member','member_id':'child','passcode':pin})
    result = home.ws.receive_json()
    assert result['type'] == 'personal_access'
    return result


def confirm(home, token, **changes):
    home.ws.send_json({'type':'confirm_memory_draft','history_token':token,'member_id':'child',
                       'confirm':True, **changes})
    result = home.ws.receive_json()
    assert result['type'] == 'memory_draft_result' and '科学' not in result['text']
    return result['text'].startswith('已确认')


def recall(home, member='child'):
    return asyncio.run(personal_answer(home.ab, '我喜欢什么', member, 'child', 'explicit'))


def test_solo_handoff_requires_same_unlock_and_positive_confirmation(home):
    probe(home)
    msg = turn(home)
    assert msg['decision'] == 'memory_pending' and '科学' not in msg['text']
    assert not home.session.authorized() and not home.session.history
    assert not home.store.get_recent_history_messages('child', limit_turns=3)
    assert recall(home)[1] == 'recall_miss'
    grant = unlock(home)
    assert grant['memory_draft'] == '我喜欢科学' and 0 < grant['draft_ms'] <= 60000
    assert recall(home)[1] == 'recall_miss'
    assert confirm(home, grant['history_token'], text='记住我喜欢天文')
    assert not confirm(home, grant['history_token'])
    assert recall(home) == ('你之前告诉我，你喜欢科学。', 'recall')
    assert recall(home, 'dad')[1] == 'recall_miss'


@pytest.mark.parametrize('faces,voice', [([0,1],'child'), ([0,2],'child'), ([0],'dad'), ([0],''), ([], 'child'), ([1],'dad')])
def test_group_unknown_conflict_and_switch_revoke_personal_access(home, faces, voice):
    assert unlock(home)['enabled']
    home.faces, home.voice = faces, voice
    probe(home)
    assert turn(home)['decision'] == 'member_locked'
    assert not home.session.authorized() and not home.session.draft and not home.session.history
    assert recall(home)[1] == 'recall_miss'


@pytest.mark.parametrize('reason', ['history_only', 'mixed', 'voice_only', 'text'])
def test_no_candidate_without_closed_explicit_joint_request(home, reason):
    if reason == 'history_only':
        home.store.set_member_ai_prefs('child', {'memory_mode':'history_only'})
    if reason == 'mixed':
        home.text += '，还有我的地址'
    if reason != 'voice_only':
        probe(home)
    assert turn(home, home.text if reason == 'text' else None)['decision'] == 'member_locked'
    assert 'memory_draft' not in unlock(home)


@pytest.mark.parametrize('change', ['expired','wrong_pin','withdraw_face','switch','voice_off','decline','wrong_token','wrong_member','policy','relock'])
def test_discard_and_recheck(home, change):
    probe(home)
    assert turn(home)['decision'] == 'memory_pending'
    if change == 'expired':
        home.session.draft = replace(home.session.draft, deadline=0)
    elif change == 'wrong_pin':
        assert not unlock(home, '654321')['enabled']
    elif change == 'withdraw_face':
        home.vault.forget('child')
    elif change == 'switch':
        for mid in ('dad','child'):
            home.ws.send_json({'type':'set_member','member_id':mid})
            assert home.ws.receive_json()['type'] == 'member_updated'
    elif change == 'voice_off':
        home.store.clear_voiceprints(member_id='child')
    grant = unlock(home)
    if change in ('expired','wrong_pin','withdraw_face','switch','voice_off'):
        assert 'memory_draft' not in grant
    else:
        assert grant['memory_draft']
        if change == 'policy':
            home.store.set_member_ai_prefs('child', {'memory_mode':'history_only'})
        if change == 'relock':
            home.ws.send_json({'type':'lock_member'})
            assert not home.ws.receive_json()['enabled']
        assert not confirm(home, 'stale' if change == 'wrong_token' else grant['history_token'],
                           confirm=change != 'decline',member_id='dad' if change == 'wrong_member' else 'child')
    assert not home.session.draft and recall(home)[1] == 'recall_miss'


def test_public_follow_up_uses_only_catalog_topic(home):
    assert turn(home,'长方形面积')['decision'] == 'ab_knowledge'
    assert home.session.public_lesson == 'area'
    assert turn(home,'我还是没懂')['decision'] == 'local_guidance'
    assert not home.session.history and not home.session.last_reply
    assert not home.store.get_recent_history_messages('child', limit_turns=3)
    assert turn(home,'我喜欢什么')['decision'] == 'member_locked'
    assert not home.session.public_lesson
