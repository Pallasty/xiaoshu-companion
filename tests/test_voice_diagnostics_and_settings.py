"""Voice diagnostics, speaker matching and transcript corrections using synthetic data."""
from __future__ import annotations

import time
from unittest.mock import AsyncMock

import numpy as np
import pytest

from server import app as api
from server import turn_diagnostics
from server.asr import correct_household_terms
from server.intent import incomplete_utterance, local_status_query
from server.speaker_id import SpeakerMatchResult, match_embedding
from tests.test_daily_readonly_role_workflows import (
    admin, connection, env, text_turn, voice_turn,  # noqa: F401
)


def test_uncertain_voice_records_metrics_without_text_by_default(env, monkeypatch):
    monkeypatch.setattr(env.rt.speaker_id, "identify", AsyncMock(return_value=
        SpeakerMatchResult(False, None, .41, .30, "low_confidence", candidate_id="dad", duration_s=1.7)))
    _, headers = admin(env)
    path = "/api/parent/advanced/turn_diagnostics"
    assert env.client.get(path).status_code == 403
    assert env.client.post(path, json={"store_text": True}).status_code == 403
    token, _ = admin(env)
    with connection(env) as ws:
        voice_turn(env, ws, "你好呀，今天过得怎么样", token=token)
    data = env.client.get(path, headers=headers).json()
    assert data["text_until"] == 0
    event = data["events"][0]
    assert event["restricted"] is True
    vp = event["voiceprint"]
    assert vp["score"] == .41 and vp["second_score"] == .30
    assert vp["margin"] == pytest.approx(.11)
    assert vp["duration_s"] == 1.7
    assert "user_text" not in event
    assert env.store.list_turns(member_id="dad") == []


def test_optional_restricted_text_expires_and_can_be_disabled(env, monkeypatch):
    token, headers = admin(env)
    path = "/api/parent/advanced/turn_diagnostics"
    assert env.client.post(path, headers=headers, json={"store_text": "yes"}).status_code == 400
    enabled = env.client.post(path, headers=headers, json={"store_text": True}).json()
    assert 0 < enabled["text_until"] - time.time() <= 86400
    with connection(env) as ws:
        voice_turn(env, ws, "我们先检查家里有哪些设备。", token=token)
    event = env.client.get(path, headers=headers).json()["events"][0]
    assert event["user_text"] == "我们先检查家里有哪些设备。"
    assert event["intent"] == "home_status"
    assert {"name": "home_status", "status": "ok"} in event["tools"]
    assert env.store.list_turns(member_id="dad") == []

    disabled = env.client.post(path, headers=headers, json={"store_text": False}).json()
    assert disabled["text_until"] == 0
    assert all("user_text" not in e for e in disabled["events"])

    turn_diagnostics.set_text_enabled(env.store, True)
    turn_diagnostics.record(env.store, {"member_id": "dad", "restricted": True}, "临时原文", "临时回答")
    now = time.time()
    monkeypatch.setattr(turn_diagnostics.time, "time", lambda: now + 86401)
    assert all("user_text" not in e for e in turn_diagnostics.list_events(env.store))
    monkeypatch.setattr(turn_diagnostics.time, "time", lambda: now + 8 * 86400)
    assert turn_diagnostics.list_events(env.store) == []


def test_consistent_voiceprint_samples_survive_an_outlier():
    a = [1.0, 0.0, 0.0, 0.0]
    b = [.96, .28, 0.0, 0.0]
    outlier = [0.0, 0.0, 1.0, 0.0]
    other = [0.0, 0.0, 0.0, 1.0]
    enrolled = {"dad": [a, b, outlier], "child": [other]}
    result = match_embedding(np.array(a, dtype=np.float32), enrolled, threshold=.52, margin=.08)
    assert result.matched and result.member_id == "dad"
    unknown = match_embedding(np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32), enrolled, threshold=.52, margin=.08)
    assert not unknown.matched


def test_recognized_voice_switches_from_mom_to_enrolled_parent(env):
    with connection(env, "mom") as ws:
        events = voice_turn(env, ws, "你好呀", member="dad")
        switched = [e for e in events if e["type"] == "member_updated"]
        assert switched and switched[-1]["active_member"]["member_id"] == "dad"
        assert switched[-1]["via"] == "voiceprint"
        assert not switched[-1]["personal_access"]


@pytest.mark.parametrize("text,expected", [
    ("小舒现在运行得怎么样？", "assistant_status"),
    ("你能连接哪些服务", "assistant_status"),
    ("查询一下家里的音响", "home_status"),
    ("打开客厅的电视", None),
    ("为什么天空是蓝色的？", None),
])
def test_more_status_questions_are_read_by_host(text, expected):
    assert local_status_query(text) == expected


def test_household_transcript_corrections_keep_unrelated_words():
    assert correct_household_terms("为什么现在每一次绘画都会自动锁定目录。") == "为什么现在每一次会话都会自动锁定目录。"
    assert correct_household_terms("生文识别没有反应") == "声纹识别没有反应"
    assert correct_household_terms("检查客厅公放状态") == "检查客厅功放状态"
    assert correct_household_terms("我想学绘画") == "我想学绘画"


def test_incomplete_sentence_asks_user_to_continue(env):
    assert incomplete_utterance("我们先。")
    assert not incomplete_utterance("好的")
    assert not incomplete_utterance("你好")
    assert not incomplete_utterance("我们先检查家里有哪些设备。")
    with connection(env) as ws:
        events = text_turn(ws, "我们先。")
    assert any(e.get("decision") == "incomplete_utterance" for e in events)
    assert env.calls == []


def test_partial_member_setting_preserves_other_settings(env):
    _, headers = admin(env)
    path = "/api/parent/advanced/member_policies/dad"
    first = env.client.post(path, headers=headers, json={
        "vision_cloud_consent": True, "public_coach_enabled": True, "public_method_enabled": True})
    assert first.status_code == 200
    second = env.client.post(path, headers=headers, json={"public_method_enabled": False})
    policy = second.json()["policy"]
    assert policy["vision_cloud_consent"] is True
    assert policy["public_coach_enabled"] is True
    assert policy["public_method_enabled"] is False
