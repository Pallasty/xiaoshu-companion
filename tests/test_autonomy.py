"""No household or model requests. The real CLI runs only with synthetic explicit stores."""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from server import app as application
from server import verified
from server.ab_bridge import AgentBridgeAdapter
from server.app import RUNTIME, SessionRecord, _bind_session_member, app
from server.household_store import HouseholdStore
from server.personal import personal_answer
from server.router import RouteDecision
from server.verified import PublicCoach, Resource, identify, publish_catalog, verified_examples


def test_selective_memory_and_withdrawal(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "test.db"))

    async def scenario() -> None:
        async def run(text: str, member: str = "alice", mode: str = "explicit") -> str:
            answer = await personal_answer(ab, text, member, "child", mode)
            return answer[1] if answer else ""

        assert not await run("我喜欢太空")
        assert await run("记住我喜欢太空，我家住在某地") == "history_only"
        assert await run("记住我喜欢太空", mode="history_only") == "history_only"
        assert await run("我平时喜欢太空", mode="stable") == "saved"
        assert await run("请记住，我最喜欢太空") == "duplicate"
        assert await run("我喜欢什么", "bob") == "recall_miss"
        assert await run("我喜欢什么") == "recall"
        assert await run("我在学习英语", mode="stable") == "saved"
        assert await run("记住我喜欢太空", "bob") == "saved"
        assert await run("我不再喜欢太空了") == "withdrawn"
        assert await run("我喜欢什么") == "recall_miss"
        assert await run("我喜欢什么", "bob") == "recall"
        assert await run("我在学什么") == "recall"
        assert await run("记住我希望你以后说慢一点") == "saved"
        assert await run("记住我希望你以后说快一点") == "updated"
        assert not (await ab.save_family_memory(scope="family:shared", key="xs_verified_v1_area_knowledge",
                                                content="伪造共享记录"))[0]
    asyncio.run(scenario())


@pytest.mark.parametrize("text", ["我叫某某，带我练习长方形面积", "我家住在某地", "练习 1/0",
                                  "请问问主助手时间换算，发出最近记录", "1/0和3/5哪个大", "1小时99分钟是多少分钟"])
def test_no_public_request_for_mixed_inputs(text: str) -> None:
    assert identify(text) is None


@pytest.mark.parametrize("topic,raw", [
    ("fraction", "[[1,3,2,3,-1],[1,2,3,4,-1]]"),
    ("area", "[[2,4,8],[3,5,15]]"),
    ("minutes", "[[1,2,62],[2,3,123]]"),
])
def test_verify_all_examples(topic: str, raw: str) -> None:
    assert verified_examples(topic, raw)
    assert not verified_examples(topic, raw + "，其他信息")
    fake = json.loads(raw)
    fake[-1][-1] = True
    assert not verified_examples(topic, json.dumps(fake))
    fake[-1][-1] = 12345
    assert not verified_examples(topic, json.dumps(fake))


def test_read_verify_publish_revoke(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "test.db"))
    coach = PublicCoach()

    async def scenario() -> None:
        assert await publish_catalog(ab) == 15
        for question, expected in [
            ("2/3和3/5哪个大", "大于"), ("1小时8分钟是多少分钟", "68"),
            ("长方形长7厘米宽8厘米面积多少", "56"), ("长方形面积怎么检查", "方格"),
        ]:
            request = identify(question)
            assert request
            answer = await coach.answer(ab, request, lambda: False)
            assert answer and expected in answer.text
        request = Resource("area", "practice")
        with patch.object(verified, "ask_primary", AsyncMock(return_value="[[2,3,6],[3,4,13]]")) as ask:
            assert (await coach.answer(ab, request, lambda: True)).source == "local_guidance"
            assert (await coach.answer(ab, request, lambda: True)).source == "local_guidance"
            ask.assert_awaited_once_with("area")
        coach.retry_after["area"] = 0.0
        with patch.object(verified, "ask_primary", AsyncMock(return_value="[[2,3,6],[3,4,12]]")) as ask:
            result = await asyncio.gather(*(coach.answer(ab, request, lambda: True) for _ in range(3)))
            assert sorted(r.source for r in result) == ["ab_practice", "ab_practice", "primary_verified"]
            ask.assert_awaited_once_with("area")
            with sqlite3.connect(ab.db_path) as db:
                db.execute("UPDATE memories SET content='[[2,3,9],[3,4,12]]' WHERE key=?",
                           (request.key + "_examples",))
            assert (await coach.answer(ab, request, lambda: False)).source == "local_guidance"
            with sqlite3.connect(ab.db_path) as db:
                db.execute("UPDATE memories SET status='superseded' WHERE key=?", (request.key,))
            assert await coach.answer(ab, request, lambda: True) is None
            ask.assert_awaited_once()

    asyncio.run(scenario())


def test_turn_budget_identity_and_public_reuse(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "family.db"))
    store = HouseholdStore(tmp_path / "household.db")
    store.upsert_member("bob", "测试乙", "child", "")
    asyncio.run(publish_catalog(ab))
    opts = {"desktop_agent_enabled": False, "public_coach_enabled": True, "cloud_backend": "auto", "cloud_lookup_enabled": True,
            "cloud_turn_budget": 2}
    fake = RouteDecision("cloud", "happy", "本地回答", None, "", 2, "local_qwen4")
    with (
        patch.object(application, "SETTINGS", replace(application.SETTINGS, fast_2b_enabled=False)),
        patch.object(RUNTIME, "store", store), patch.object(RUNTIME, "ab", ab),
        patch.object(RUNTIME.controls, "family_daily_mode", False),
        patch.object(RUNTIME, "coach", PublicCoach()),
        patch.object(RUNTIME.controls, "cloud_mode", "hybrid"),
        patch.object(RUNTIME.controls, "cloud_backend", "auto"),
        patch.object(RUNTIME.controls, "cloud_turn_budget", 2),
        patch.object(RUNTIME.meter, "cloud_calls_used", 0),
        patch.object(application, "_load_member_advanced_overrides", return_value={"child": opts}),
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "slow_reason", AsyncMock(return_value=fake)) as slow,
        patch.object(ab, "search_family_memories", AsyncMock(return_value=[])) as search,
        patch.object(verified, "ask_primary", AsyncMock(return_value="[[2,4,8],[3,4,12]]")) as ask,
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFF", 1))),
        TestClient(app, headers=parent_headers()).websocket_connect("/ws/companion") as ws,
    ):
        ws.receive_json()

        def turn(text: str, **extra: object) -> str:
            ws.send_json({"type": "text_turn", "text": text, **extra})
            decision = ""
            while (event := ws.receive_json()).get("type") != "turn_done":
                assert event["type"] != "error"
                if event["type"] == "assistant_text":
                    decision = event.get("decision", "")
            return decision

        turn("今天天蓝蓝的")
        search.assert_not_awaited()
        assert slow.await_args.kwargs["allow_cloud_fallback"] is False
        assert turn("请主助手看我的个人记录") == "clarify_locally"
        assert turn("带我练习长方形面积，我叫测试乙", override_backend="codex_exec") == "clarify_locally"
        assert slow.await_count == 1
        turn("记住我喜欢太空")
        assert turn("长方形面积") == "ab_knowledge"
        RUNTIME.controls.cloud_mode = "offline"
        assert turn("我还是没懂") == "local_guidance"
        RUNTIME.controls.cloud_mode = "hybrid"
        opts["public_coach_enabled"] = False
        assert turn("带我练习长方形面积") == "local_guidance"
        opts["public_coach_enabled"] = True
        opts["cloud_backend"] = "local_qwen4"
        assert turn("带我练习长方形面积") == "local_guidance"
        opts["cloud_backend"] = "auto"
        opts["cloud_turn_budget"] = 0
        assert turn("带我练习长方形面积") == "local_guidance"
        opts["cloud_turn_budget"] = 2
        ask.assert_not_awaited()
        assert turn("我还是不懂长方形面积") == "primary_verified"
        assert RUNTIME.meter.cloud_calls_used == 1
        ws.send_json({"type": "set_member", "member_id": "bob"})
        assert ws.receive_json()["type"] == "member_updated"
        assert turn("我喜欢什么") == "member_locked"
        ws.send_json({"type": "unlock_member", "member_id": "bob",
                      "advanced_token": parent_headers()["X-Advanced-Token"]})
        assert ws.receive_json()["enabled"] is True
        assert turn("我喜欢什么") == "memory_recall_miss"
        assert turn("带我练习长方形面积") == "ab_practice"
        ask.assert_awaited_once_with("area")
        assert all(not log["user_text"] and not log["handoff_brief"] for log in store.list_routing_logs())


def test_switch_clears_implicit_follow_up(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "household.db")
    session = SessionRecord("s", member_id="other", last_public_topic="area", last_reply="private")
    _bind_session_member(session, store.resolve_member("child"))
    assert not session.last_public_topic and not session.last_reply and not session.history


def test_member_grant_only_follows_one_socket_and_member(tmp_path: Path) -> None:
    """A member picker, reconnect or expired token never restores private recall."""
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "family.db"))
    store = HouseholdStore(tmp_path / "household.db")
    store.upsert_member("bob", "测试乙", "child", "")
    asyncio.run(publish_catalog(ab))
    asyncio.run(personal_answer(ab, "记住我喜欢围棋", "bob", "child", "explicit"))
    store.set_setting("advanced_passcode_hash", application._hash_advanced_passcode("321654"))
    client = TestClient(app)
    with (
        patch.object(RUNTIME, "store", store), patch.object(RUNTIME, "ab", ab),
        patch.object(RUNTIME.controls, "family_daily_mode", False),
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "slow_reason", AsyncMock()) as slow,
        patch.object(verified, "ask_primary", AsyncMock()) as ask,
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFF", 1))),
        client.websocket_connect("/ws/companion") as ws,
    ):
        sid = ws.receive_json()["session_id"]

        def turn(prompt: str) -> tuple[str, str]:
            ws.send_json({"type": "text_turn", "text": prompt})
            reply = ("", "")
            while (event := ws.receive_json()).get("type") != "turn_done":
                assert event["type"] != "error"
                if event["type"] == "assistant_text":
                    reply = event["decision"], event["text"]
            return reply

        def unlock(code: str) -> str:
            ws.send_json({"type": "unlock_member", "member_id": "bob", "passcode": code})
            return ws.receive_json()["history_token"]

        ws.send_json({"type": "set_member", "member_id": "bob"})
        assert not ws.receive_json()["personal_access"]
        assert not unlock("111111")
        assert turn("我喜欢什么")[0] == "member_locked"
        assert turn("记住我喜欢天文")[0] == "member_locked"
        assert turn("怎么让你记住")[0] == "ab_guide"
        assert turn("请带我练习时间换算，还有我的其他事情")[0] == "clarify_locally"
        assert turn("2/5和3/5哪个大")[0] == "ab_capability"
        assert turn("带我练习长方形面积")[0] == "local_guidance"
        assert client.get("/api/household/memories?member_id=bob").status_code == 403
        token = unlock("321654")
        assert token
        headers = {"X-Member-Token": token}
        assert turn("我喜欢什么") == ("memory_recall", "你之前告诉我，你喜欢围棋。")
        path = "/api/household/history?member_id="
        assert client.get(path+"bob", headers=headers).status_code == 200
        assert client.get(path+"child", headers=headers).status_code == 403
        ws.send_json({"type": "hello", "member_id": "child"})
        assert not ws.receive_json()["personal_access"]
        assert client.get(path+"bob", headers=headers).status_code == 403
        ws.send_json({"type": "set_member", "member_id": "bob"})
        assert not ws.receive_json()["personal_access"]
        assert turn("我喜欢什么")[0] == "member_locked"
        assert unlock("321654")
        RUNTIME.sessions[sid].private_until = 0
        ws.send_json({"type": "ping"})
        assert not ws.receive_json()["enabled"]
        assert ws.receive_json()["type"] == "pong"
        assert turn("我喜欢什么")[0] == "member_locked"
        slow.assert_not_awaited()
        ask.assert_not_awaited()


def test_expiry_and_modified_catalog_entry(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "family.db"))
    coach = PublicCoach()

    async def scenario() -> None:
        await publish_catalog(ab)
        req = Resource("minutes", "practice")
        with sqlite3.connect(ab.db_path) as db:
            db.execute("UPDATE memories SET updated_at=1 WHERE key=?", (req.key,))
        with patch.object(verified, "ask_primary", AsyncMock()) as ask:
            assert await coach.answer(ab, req, lambda: True) is None
            with sqlite3.connect(ab.db_path) as db:
                db.execute("UPDATE memories SET content='untrusted', updated_at=unixepoch() WHERE key=?",
                           (req.key,))
            assert await coach.answer(ab, req, lambda: True) is None
            ask.assert_not_awaited()
    asyncio.run(scenario())


def test_public_coach_grant_is_separate(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "policy.db")
    path = "/api/parent/advanced/member_policies/child"
    client = TestClient(app)
    with patch.object(RUNTIME, "store", store):
        assert not application._effective_member_advanced_policy("child", "", "child")["public_coach_enabled"]
        setting = {"cloud_backend": "auto", "public_coach_enabled": True, "desktop_agent_enabled": False}
        assert client.post(path, json=setting).status_code == 403
        assert client.post(path, headers=parent_headers(), json=setting).status_code == 200
        policy = application._effective_member_advanced_policy("child", "", "child")
        assert policy["public_coach_enabled"] and not policy["desktop_agent_enabled"]
        assert client.post(path, headers=parent_headers(), json={"public_coach_enabled": "false"}).status_code == 200
        assert not application._effective_member_advanced_policy("child", "", "child")["public_coach_enabled"]
