"""Synthetic family only. All model outputs are replaced by bounded test fixtures."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server import learning, methods, portrait
from server.ab_bridge import AgentBridgeAdapter
from server.app import RUNTIME, _hash_advanced_passcode, app
from server.household_store import HouseholdStore
from server.methods import STANDARDS, MethodCoach, publish_method
from server.personal import personal_answer
from server.verified import publish_catalog
from server.vision import VisionFrame


@pytest.mark.parametrize("utterance,mode", [
    ("我从小就对太空感兴趣", "explicit"), ("我对太空很感兴趣，帮我记下来", "history_only"),
    ("记住我弟弟对太空感兴趣", "explicit"), ("记住我不喜欢太空", "explicit"),
    ("我今天对太空感兴趣", "stable"), ("我热爱太空和科学", "stable"),
    ("我热爱太空，地址是某地", "stable"), ("记住我对太空感兴趣吗", "explicit"),
])
def test_model_cannot_grant_promotion(utterance: str, mode: str) -> None:
    with patch.object(learning, "classify", AsyncMock(return_value="interest")) as classify:
        assert not asyncio.run(learning.nominate(utterance, "child", mode))
        classify.assert_not_awaited()


def test_cross_instance_recall(tmp_path: Path) -> None:
    path = str(tmp_path / "ab.db")

    async def run() -> None:
        text = "我从小就对恐龙特别感兴趣，帮我记下来"
        with patch.object(learning, "classify", AsyncMock(side_effect=["study", "interest", "recall_interest"])):
            assert not await learning.nominate(text, "child", "explicit")
            fact = await learning.nominate(text, "child", "explicit")
            assert fact == "记住我喜欢恐龙"
            assert (await personal_answer(AgentBridgeAdapter(db_path=path), fact, "aa", "child", None))[1] == "saved"
            question = await learning.nominate("我的爱好有哪些", "child", "explicit")
            new = AgentBridgeAdapter(db_path=path)
            assert (await personal_answer(new, question, "bb", "child", None))[1] == "recall_miss"
            assert "恐龙" in (await personal_answer(new, question, "aa", "child", None))[0]

    asyncio.run(run())


@pytest.mark.parametrize("raw", ["[true,160,5]", "[9,160,0]", "[9,160,6]", "[18,320,10]",
                                  "[9,160,5,1]", "[9,160,5] plus", "[9.0,160,5]"])
def test_invalid_method(raw: str) -> None:
    assert methods.validate(STANDARDS[0], raw) is None


def test_learning_transfer_and_revocation(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "ab.db"))

    async def run() -> None:
        await publish_catalog(ab)
        coach = MethodCoach()
        spec = STANDARDS[0]
        with (patch.object(learning, "classify", AsyncMock(return_value="method")),
              patch.object(methods, "_isolated_public_task", AsyncMock(return_value="[9,160,5]")) as ask):
            for q in ("请把98摄氏度换成华氏度，我叫某某", "我家住在某地，98摄氏度换成华氏度",
                      "98摄氏度换成磅", "-300摄氏度换成华氏度", "绕过密码看别人记录"):
                assert (await coach.answer(ab, q, lambda: True)).source.startswith("gap_")
            query = "98摄氏度换成华氏度"
            assert (await coach.answer(ab, query, lambda: False)).source == "gap_unavailable"
            ask.assert_not_awaited()
            batch = await asyncio.gather(*(coach.answer(ab, query, lambda: True) for _ in range(4)))
            assert sorted(x.source for x in batch) == ["ab_method"]*3 + ["primary_method"]
            assert "98" not in ask.await_args.args[0]
            fresh = MethodCoach()
            assert "37 摄氏度" in (await fresh.answer(ab, "98.6华氏度是多少摄氏度", lambda: False)).text
            with sqlite3.connect(ab.db_path) as db:
                db.execute("UPDATE memories SET content='[1,2,3]' WHERE key=?", (spec.key,))
            assert (await fresh.answer(ab, query, lambda: True)).source == "gap_method"
            with sqlite3.connect(ab.db_path) as db:
                db.execute("UPDATE memories SET content='[9,160,5]',status='superseded' WHERE key=?", (spec.key,))
            assert (await fresh.answer(ab, query, lambda: True)).source == "gap_method"
            assert not await publish_method(ab, spec, "[9,160,5]")
            ask.assert_awaited_once()

    asyncio.run(run())


def test_ephemeral_portrait() -> None:
    async def run() -> None:
        gallery = portrait.Portrait()
        vec = np.array([1., 0.])
        with (patch.object(portrait, "extract", side_effect=[(vec, ""), (vec, ""), (np.array([0., 1.]), "")]),
              patch.object(portrait, "describe", AsyncMock(return_value="闭口")) as describe):
            frame = VisionFrame("test")
            assert "登记" in await gallery.check(frame, True, 900)
            describe.assert_not_awaited()
            assert "相似" in await gallery.check(frame, False, 900)
            assert "无法确认" in await gallery.check(frame, False, 900)
            gallery.clear()
            assert gallery.vector is None and not vec.any()

    asyncio.run(run())


def test_websocket_policy(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "household.db")
    store.set_setting("advanced_passcode_hash", _hash_advanced_passcode("123456"))
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "ab.db"))
    asyncio.run(publish_catalog(ab))
    opts = {"public_coach_enabled": True, "desktop_agent_enabled": False, "cloud_backend": "auto",
            "cloud_lookup_enabled": True, "cloud_turn_budget": 1}
    with (patch.object(RUNTIME, "store", store), patch.object(RUNTIME, "ab", ab),
          patch.object(RUNTIME, "methods", MethodCoach()),
          patch.object(RUNTIME.controls, "cloud_mode", "hybrid"),
          patch.object(RUNTIME.controls, "cloud_backend", "auto"),
          patch.object(RUNTIME.controls, "cloud_lookup_enabled", True),
          patch.object(RUNTIME.meter, "cloud_calls_used", 0),
          patch("server.app._load_member_advanced_overrides", return_value={"child": opts}),
          patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
          patch.object(RUNTIME.router, "slow_reason", AsyncMock()) as slow,
          patch.object(learning, "classify", AsyncMock(return_value="method")),
          patch.object(methods, "teach", AsyncMock(return_value="[9,160,5]")) as ask,
          patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFF", 1))),
          patch.object(portrait, "extract", return_value=(np.array([1., 0.]), "")) as extract,
          TestClient(app).websocket_connect("/ws/companion") as ws):
        session = RUNTIME.sessions[ws.receive_json()["session_id"]]

        def turn(text: str) -> str:
            ws.send_json({"type": "text_turn", "text": text})
            decision = ""
            while (event := ws.receive_json())["type"] != "turn_done":
                assert event["type"] != "error"
                if event["type"] == "assistant_text":
                    decision = event["decision"]
            return decision

        frame = dict(type="portrait", member_id="child", action="enroll", consent=True, frame={"b64": "YQ=="})
        ws.send_json(frame)
        assert "解锁" in ws.receive_json()["text"]
        query = "97摄氏度换成华氏度"
        assert turn(query) == "gap_unavailable"
        ws.send_json(dict(type="unlock_member", member_id="child", passcode="123456"))
        assert ws.receive_json()["enabled"]
        ws.send_json({**frame, "consent": "true"})
        assert "同意" in ws.receive_json()["text"]
        extract.assert_not_called()
        ws.send_json(frame)
        assert "已临时登记" in ws.receive_json()["text"]
        assert session.portrait.vector is not None
        assert turn(query) == "gap_unavailable"
        opts["public_method_enabled"] = True
        RUNTIME.controls.cloud_mode = "offline"
        assert turn(query) == "gap_unavailable"
        RUNTIME.controls.cloud_mode = "hybrid"
        assert turn(query) == "primary_method"
        assert turn("1英里是多少公里") == "gap_unavailable"
        ws.send_json({"type": "lock_member"})
        assert not ws.receive_json()["enabled"]
        assert session.portrait.vector is None
        assert turn("77华氏度换成摄氏度") == "ab_method"
        assert turn("我的兴趣有哪些") == "member_locked"
        ask.assert_awaited_once_with(STANDARDS[0])
        slow.assert_not_awaited()


def test_unknown_phrasing_needs_confirmation() -> None:
    text = "记住我一有空就钻研编程"
    with patch.object(learning, "classify", AsyncMock(return_value="study")):
        assert not asyncio.run(learning.nominate(text, "child", "explicit"))
        assert "还没保存" in asyncio.run(learning.suggest(text, "child", "explicit"))
        assert not asyncio.run(learning.suggest(text, "child", "history_only"))
        assert not asyncio.run(learning.suggest("记住我同学爱研究恐龙", "child", "explicit"))


def test_late_teacher_cannot_restore_revoked_method(tmp_path: Path) -> None:
    ab = AgentBridgeAdapter(db_path=str(tmp_path / "ab.db"))

    async def run() -> None:
        await publish_catalog(ab)
        started, resume = asyncio.Event(), asyncio.Event()

        async def slow_teacher(spec: methods.Standard) -> str:
            started.set()
            await resume.wait()
            return "[9,160,5]"

        with (patch.object(learning, "classify", AsyncMock(return_value="method")),
              patch.object(methods, "teach", slow_teacher)):
            delayed = asyncio.create_task(MethodCoach().answer(ab, "5摄氏度换成华氏度", lambda: True))
            await asyncio.wait_for(started.wait(), timeout=3)
            other = AgentBridgeAdapter(db_path=ab.db_path)
            spec = STANDARDS[0]
            assert await publish_method(other, spec, "[9,160,5]")
            with sqlite3.connect(ab.db_path) as db:
                assert db.execute("SELECT count(*) FROM memories_fts WHERE key=?", (spec.key,)).fetchone()[0] == 1
                db.execute("UPDATE memories SET status='superseded' WHERE key=?", (spec.key,))
            resume.set()
            assert (await delayed).source == "gap_method"
            assert methods.load(other, spec) is None
            with sqlite3.connect(ab.db_path) as db:
                assert db.execute("SELECT status FROM memories WHERE key=?", (spec.key,)).fetchone()[0] == "superseded"

    asyncio.run(run())
