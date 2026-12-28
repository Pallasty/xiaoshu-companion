"""Daily local reads, per-turn voice restrictions and role workflows; synthetic data only."""
from __future__ import annotations

import asyncio
import json
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from server import app as api
from server import router
from server.ab_bridge import AbStatus
from server.cloud_agent import CloudAgentResult
from server.household_store import HouseholdStore
from server.intent import local_status_query
from server.speaker_id import SpeakerMatchResult


@pytest.fixture
def env(tmp_path, monkeypatch):
    rt = api.RUNTIME
    store = HouseholdStore(tmp_path / "household.db")
    monkeypatch.setattr(api, "SETTINGS", replace(api.SETTINGS, fast_2b_enabled=False))
    monkeypatch.setattr(rt, "store", store)
    monkeypatch.setattr(rt, "advanced_tokens", {})
    monkeypatch.setattr(rt, "lock_events", deque(maxlen=100), raising=False)
    monkeypatch.setattr(rt.controls, "family_daily_mode", True)
    monkeypatch.setattr(rt.controls, "voiceprint_enabled", True)
    monkeypatch.setattr(rt.controls, "cloud_mode", "hybrid")
    monkeypatch.setattr(rt.controls, "cloud_backend", "auto")
    monkeypatch.setattr(rt.controls, "onkyo_l1_enabled", False)
    monkeypatch.setattr(rt.controls, "onkyo_ducking_enabled", False)
    monkeypatch.setattr(rt.ab, "get_status", AsyncMock(return_value=AbStatus(True, "测试")))
    monkeypatch.setattr(rt.ab, "memory_ready", lambda: True)
    monkeypatch.setattr(rt.ab, "search_family_memories", AsyncMock(return_value=[]))
    monkeypatch.setattr(rt.router, "check_fast_llm_health", AsyncMock(return_value=True))
    monkeypatch.setattr(api, "_stream_tts_reply", AsyncMock())
    monkeypatch.setattr(api, "record_and_sync_op_logs", AsyncMock())
    search = AsyncMock(return_value={"links": []})
    monkeypatch.setattr(api, "search_cn_knowledge_and_videos", search)
    inventory = AsyncMock(return_value={
        "adapters": {"onkyo": {"name": "客厅安桥功放", "online": True}},
        "recent_audit": [{"private": "audit"}],
    })
    monkeypatch.setattr(rt.home_gateway, "list_devices_l0", inventory)
    control = AsyncMock()
    monkeypatch.setattr(rt.home_gateway, "dispatch", control)
    monkeypatch.setattr(rt.onkyo, "execute_l1", control)
    calls = []

    async def local_model(**kwargs):
        calls.append(kwargs)
        return CloudAgentResult(raw_content=json.dumps(
            {"reply": "已读取本地状态。", "emotion": "gentle"}, ensure_ascii=False))

    monkeypatch.setattr(router, "run_openai_compatible_agent", local_model)
    external = AsyncMock(return_value=router.RouteDecision(
        "cloud", "gentle", "外部代理回答", None, "", 1, "codex_exec"))
    monkeypatch.setattr(rt.router, "_slow_reason_codex_exec", external)
    monkeypatch.setattr(rt.router, "_slow_reason_cursor_cli", external)
    state = SimpleNamespace(text="你好", speaker=SpeakerMatchResult(True, "dad", .9, .1, "matched"))

    async def transcribe(*args, **kwargs):
        return SimpleNamespace(text=state.text, elapsed_ms=1, duration_s=1.0)

    async def identify(*args, **kwargs):
        return state.speaker

    monkeypatch.setattr(rt.asr, "transcribe", transcribe)
    monkeypatch.setattr(rt.speaker_id, "identify", identify)
    store.add_voiceprint("dad", [0.1, 0.2])
    store.add_voiceprint("child", [0.2, 0.1])
    return SimpleNamespace(rt=rt, store=store, calls=calls, inventory=inventory, control=control,
                           search=search, external=external, state=state,
                           client=TestClient(api.app))


def collect(ws, stop=("turn_done",)):
    events = []
    while True:
        event = ws.receive_json()
        events.append(event)
        if event["type"] in stop:
            return events


@contextmanager
def connection(env, member="dad", kind="phone", room="living_room"):
    with env.client.websocket_connect("/ws/companion") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "hello", "member_id": member, "body_id": f"{kind}-test1234",
                      "satellite_kind": kind, "room": room})
        collect(ws, ("member_updated", "member_prefs"))
        yield ws


def text_turn(ws, text, **extra):
    ws.send_json({"type": "text_turn", "text": text, **extra})
    events = collect(ws)
    assert not [e for e in events if e["type"] == "error"], events
    return events


def voice_turn(env, ws, text, reason="low_confidence", member=None, token=""):
    env.state.text = text
    env.state.speaker = SpeakerMatchResult(bool(member), member, .9 if member else .2, .1,
                                           "matched" if member else reason)
    ws.send_json({"type": "audio_turn", "audio_b64": "YQ==", "advanced_token": token})
    events = collect(ws)
    assert not [e for e in events if e["type"] == "error"], events
    return events


def admin(env):
    token = env.rt.issue_advanced_token("dad")[0]
    return token, {"X-Advanced-Token": token}


@pytest.mark.parametrize("member", ["dad", "child"])
@pytest.mark.parametrize("text", [
    "我们先来检查家里有哪些你可见的设备。",
    "我们先检查家里有哪些设备。",
    "我们现在来检查一下家里设备的状态。",
    "我们来检查一下，当前你能看见家里有哪些设备。",
])
def test_daily_device_queries_read_local_inventory(env, member, text):
    with connection(env, member) as ws:
        events = text_turn(ws, text)
    env.inventory.assert_awaited_once()
    env.search.assert_not_awaited()
    env.external.assert_not_awaited()
    env.control.assert_not_awaited()
    assert not env.calls
    answer, = [event for event in events if event["type"] == "assistant_text"]
    assert answer["decision"] == "status_snapshot"
    assert "安桥功放可达" in answer["text"] and "手机" in answer["text"]
    assert "phone-test1234" not in answer["text"] and "audit" not in answer["text"]


def test_assistant_status_is_verified_without_web_search(env):
    with connection(env) as ws:
        events = text_turn(ws, "你好，我们来检查一下你最新的状态。")
    assert not env.calls
    assert any("本地模型正常" in e.get("text", "") for e in events)
    env.rt.router.check_fast_llm_health.assert_awaited()
    env.search.assert_not_awaited()
    env.external.assert_not_awaited()


def test_private_context_exposes_only_local_read_tools(env):
    with connection(env) as ws:
        text_turn(ws, "我的书签讲到哪了")
    call = env.calls[-1]
    executor = call["tool_executor"]
    assert call["enable_tools"] is True
    assert executor.allowed_tools <= {"home_status", "assistant_status", "ab_memory_search", "story_bookmark"}
    assert "home_status" in executor.allowed_tools


def test_guest_does_not_read_household_devices(env):
    with connection(env, "guest") as ws:
        text_turn(ws, "我们先检查家里有哪些设备。")
    env.inventory.assert_not_awaited()
    prompt = json.dumps(env.calls[-1]["messages"], ensure_ascii=False)
    assert "访客公开对话" in prompt
    assert not env.calls[-1]["enable_tools"]


def test_local_readonly_executor_rejects_writes_and_external_calls():
    from server.cloud_agent import HostToolExecutor
    executor = HostToolExecutor(ab=None, store=None, home_gateway=None,
                                member_id="dad", member_role="parent", local_readonly=True)

    async def run():
        for name, args in [
            ("parent_fs_write", {"path": "/tmp/x", "content": "x"}),
            ("github_read", {}),
            ("propose_action", {}),
            ("story_bookmark", {"action": "save", "title": "x"}),
        ]:
            result, step = await executor.execute(name, args)
            assert not result["ok"] and step.status == "rejected"
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["audio_too_short", "low_confidence", "ambiguous"])
def test_uncertain_voice_on_personal_phone_preserves_unlock(env, reason):
    token, _ = admin(env)
    with connection(env, "dad", "phone") as ws:
        session = next(iter(env.rt.sessions.values()))
        session.history = [{"role": "user", "content": "私人历史内容"}]
        events = voice_turn(env, ws, "帮我检查电脑目录", reason=reason, token=token)
        assert env.rt.verify_advanced_token(token) == "dad"
        assert not any(e["type"] == "personal_access" and not e["enabled"] for e in events)
        uncertain = next(e for e in events if e["type"] == "speaker_uncertain")
        assert uncertain["retained_unlock"] is True
        env.external.assert_not_awaited()
        prompt = json.dumps(env.calls[-1]["messages"], ensure_ascii=False)
        assert "私人历史内容" not in prompt
        assert session.history == [{"role": "user", "content": "私人历史内容"}]

        text_turn(ws, "帮我检查电脑目录", advanced_token=token)
        env.external.assert_awaited_once()
        assert env.external.await_args.kwargs["cli_params"]["agent_workspace_dir"]

        events = voice_turn(env, ws, "你好呀", member="child", token=token)
        assert any(e["type"] == "member_updated" for e in events)
        assert env.rt.verify_advanced_token(token) is None
    reasons = [e["reason"] for e in env.rt.lock_events]
    assert f"voiceprint:{reason}" in reasons
    assert "voiceprint:different_member" in reasons


@pytest.mark.parametrize("kind,room", [("pad", "living_room"), ("desktop", "living_room"),
                                       ("esp32_box", "living_room")])
def test_uncertain_voice_on_shared_terminal_still_locks(env, kind, room):
    token, _ = admin(env)
    with connection(env, "dad", kind, room) as ws:
        events = voice_turn(env, ws, "帮我检查电脑目录", token=token)
        assert any(e["type"] == "personal_access" and not e["enabled"] for e in events)
        assert env.rt.verify_advanced_token(token) is None
        env.external.assert_not_awaited()


def test_uncertain_voice_blocks_memory_and_device_control(env):
    token, _ = admin(env)
    with connection(env) as ws:
        events = voice_turn(env, ws, "我喜欢什么", token=token)
        assert any(e.get("decision") == "identity_restricted" for e in events)
        voice_turn(env, ws, "客厅静音", token=token)
        env.control.assert_not_awaited()
        assert env.rt.verify_advanced_token(token) == "dad"


def test_personal_conversation_unlock_survives_uncertain_voice(env, monkeypatch):
    monkeypatch.setattr(api, "_approve_member", lambda msg: True)
    with connection(env, "dad", "desktop", "study") as ws:
        ws.send_json({"type": "unlock_member", "member_id": "dad", "passcode": "123456"})
        assert collect(ws, ("personal_access",))[-1]["enabled"]
        voice_turn(env, ws, "我们先检查家里有哪些设备。")
        session = next(iter(env.rt.sessions.values()))
        assert session.authorized()
        env.inventory.assert_awaited_once()


def test_role_workflow_configuration_and_execution(env):
    path = "/api/parent/advanced/role_workflows"
    assert env.client.get(path).status_code == 403
    assert env.client.post(path + "/child", json={"workflow": "conversation"}).status_code == 403
    _, headers = admin(env)
    initial = env.client.get(path, headers=headers).json()
    assert initial["roles"]["parent"]["workflow"] == "parent_assistant"
    assert initial["roles"]["child"]["workflow"] == "child_learning"
    assert initial["roles"]["guest"]["workflow"] == "guest_public"

    bad = env.client.post(path + "/child", headers=headers, json={"tools": ["parent_fs_write"]})
    assert bad.status_code == 400
    assert env.client.post(path + "/guest", headers=headers,
                           json={"backend": "codex_exec"}).status_code == 400

    saved = env.client.post(path + "/child", headers=headers,
                            json={"tools": ["assistant_status"], "instructions": "使用简短句子。"})
    assert saved.status_code == 200
    with connection(env, "child") as ws:
        events = text_turn(ws, "我们先检查家里有哪些设备。")
        assert any("未开放" in e.get("text", "") for e in events)
        assert not env.calls
        text_turn(ws, "为什么家里的设备掉线了？")
        env.inventory.assert_not_awaited()
        prompt = json.dumps(env.calls[-1]["messages"], ensure_ascii=False)
        assert "儿童学习陪伴" in prompt and "使用简短句子。" in prompt

    saved = env.client.post(path + "/parent", headers=headers, json={"backend": "cursor_cli"})
    assert saved.status_code == 200
    with connection(env, "dad") as ws:
        text_turn(ws, "你好呀，今天过得怎么样")
        env.external.assert_awaited_once()

    # An explicit member backend takes precedence over the role default.
    env.external.reset_mock()
    resp = env.client.post("/api/parent/advanced/member_policies/dad", headers=headers,
                           json={"cloud_backend": "local_qwen4"})
    assert resp.status_code == 200
    with connection(env, "dad") as ws:
        text_turn(ws, "你好呀，今天过得怎么样")
    env.external.assert_not_awaited()
    resp = env.client.post("/api/parent/advanced/member_policies/dad", headers=headers,
                           json={"cloud_backend": "inherit"})
    assert resp.json()["policy"]["resolved_cloud_backend"] == "cursor_cli"

    reset = env.client.post(path + "/child", headers=headers, json={"reset": True})
    assert "home_status" in reset.json()["roles"]["child"]["tools"]
    logs = env.client.get("/api/parent/advanced/lock_events", headers=headers)
    assert logs.status_code == 200


def test_role_backend_does_not_grant_desktop_access(env):
    _, headers = admin(env)
    env.client.post("/api/parent/advanced/role_workflows/child", headers=headers,
                    json={"backend": "codex_exec"})
    policy = api._effective_member_advanced_policy("child", "小朋友", "child")
    assert policy["resolved_cloud_backend"] == "local_qwen4"


@pytest.mark.parametrize("text,expected", [
    ("打开客厅的电视", None),
    ("为什么天空是蓝色的？", None),
    ("你好呀，今天过得怎么样", None),
    ("我们现在来看一下HA，现在正不正常？", "home_status"),
    ("检查电脑目录里的代码", None),
])
def test_local_status_intent(text, expected):
    assert local_status_query(text) == expected
