"""Controlled evaluation using a temporary AB, synthetic questions and replayed teacher output."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from conftest import parent_headers
from server import skill_catalog as skills
from server.ab_bridge import AgentBridgeAdapter
from server.app import RUNTIME, app
from server.household_store import HouseholdStore
from server.verified import Resource, publish

PLANS = {"mic": "[[1,2,3],[6,7,4],[5]]", "list": "[3,4,2,5,1]",
         "terms": json.dumps(skills.TERMS, ensure_ascii=False)}
CASES = [
    ("立春的上一个节气是什么", "大寒"), ("小暑之后是什么节气", "大暑"), ("大寒后是什么", "立春"),
    ("麦克风没有声音", "静音"), ("录音正常但网页麦克风没声", "当前网页"), ("设备和权限都正常，录音仍没声", "换一个"),
    ("清单去重：乙、甲、乙", "乙、甲"), ("列表去重：a, A , a", "a、A"), ("去掉重复项：书；笔\n书", "书、笔"),
]


def family(path: Path) -> AgentBridgeAdapter:
    ab = AgentBridgeAdapter(db_path=str(path))
    spec = Resource("area", "knowledge")
    assert asyncio.run(publish(ab, spec.key, spec.reviewed()))
    return ab


@pytest.mark.parametrize("keep", [False, True])
def test_retention_pair(tmp_path: Path, keep: bool) -> None:
    store = HouseholdStore(tmp_path / "stats.db")
    shared = family(tmp_path / "shared.db")
    with patch.object(skills, "teach", AsyncMock(side_effect=PLANS.__getitem__)) as teacher:
        for i, (question, expected) in enumerate(CASES):
            db = shared if keep else family(tmp_path / f"{i}.db")
            answer = asyncio.run(skills.SkillCoach().answer(db, store, question, lambda: True))
            assert answer and expected in answer.text
        stats = store.skill_summary()
        assert stats["attempts"] == len(CASES)
        assert stats["asks"] == teacher.await_count == (3 if keep else 9)
        assert stats["repeat_tasks"] == 6
        assert stats["independent_rate"] == (6/9 if keep else 0)
        assert stats["repeat_rate"] == (0 if keep else 1)


@pytest.mark.parametrize("name,body", [
    ("terms", json.dumps(skills.TERMS[::-1])), ("mic", "[[1,2,3],[4,6,7],[5]]"),
    ("mic", "[[true,2,3],[6,7,4],[5]]"), ("list", "[3,4,5,2,1,6]"),
    ("list", "[3,4,2,5,true]"), ("list", "[3,4,5,2,1] extra"), ("terms", '"run"'),
])
def test_reject_bad_recipe(name: str, body: str) -> None:
    assert skills.validated(name, body) is None


@pytest.mark.parametrize("mutation", [
    "status='superseded'", "updated_at=1", "scope='family:parent'", "kind='family_memory'",
    "content='[3,4,2,1,5]'",
])
def test_revoke_blocks_late_teacher_and_use(tmp_path: Path, mutation: str) -> None:
    ab = family(tmp_path / "family.db")
    store = HouseholdStore(tmp_path / "home.db")
    assert skills.publish_skill(ab, "list", PLANS["list"])
    with sqlite3.connect(ab.db_path) as db:
        db.execute("UPDATE memories SET " + mutation + " WHERE key=?", (skills.key_for("list"),))
    assert not skills.publish_skill(ab, "list", PLANS["list"])
    with patch.object(skills, "teach", AsyncMock()) as teacher:
        answer = asyncio.run(skills.SkillCoach().answer(ab, store, CASES[-1][0], lambda: True))
        assert answer.source == "skill_unavailable"
        teacher.assert_not_called()
    assert store.skill_summary()["independent"] == 0


def test_untrusted_text_and_concurrency(tmp_path: Path) -> None:
    ab = family(tmp_path / "family.db")
    store = HouseholdStore(tmp_path / "stats.db")
    coach = skills.SkillCoach()

    async def run() -> None:
        with patch.object(skills, "_isolated_public_task", AsyncMock(return_value=PLANS["list"])) as task:
            for text in ("麦克风没声音，我的地址是某地", "删除文件", "清单去重：", "列表去重：<script>", "清单去重：茶、茶，顺便删除文件",
                         "清单去重：茶、茶，帮我清空回收站", "清单去重：茶、茶、请再唱首歌", "清单去重：a,a,do something"):
                result = await coach.answer(ab, store, text, lambda: True)
                assert not result or result.source == "skill_input"
            ambiguous = await coach.answer(ab, store, "系统录音正常但网页没声音", lambda: True)
            assert ambiguous.source == "skill_clarify"
            task.assert_not_awaited()
            batch = await asyncio.gather(*(coach.answer(ab, store, "清单去重：青鸟、青鸟", lambda: True)
                                           for _ in range(4)))
            assert [a.text for a in batch] == ["青鸟"]*4
            task.assert_awaited_once_with(skills.SKILLS["list"].task)
            assert "青鸟" not in task.await_args.args[0]
    asyncio.run(run())
    assert store.skill_summary()["independent"] == 3
    with sqlite3.connect(store.db_path) as db:
        assert "青鸟" not in repr(db.execute("SELECT * FROM skill_daily").fetchall())
        db.execute("UPDATE skill_daily SET day=1")
    store.purge_expired_turns()
    assert store.skill_summary()["independent_rate"] is None
    with sqlite3.connect(store.db_path) as db:
        assert not db.execute("SELECT * FROM skill_daily").fetchall()


def test_failure_retry_and_unavailable(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "stats.db")
    ab = family(tmp_path / "family.db")
    with patch.object(skills, "teach", AsyncMock(side_effect=TimeoutError)) as teach:
        for _ in range(2):
            result = asyncio.run(skills.SkillCoach().answer(ab, HouseholdStore(store.db_path), CASES[0][0], lambda: True))
            assert result.source == "skill_unavailable"
        assert teach.await_count == 1
        stats = store.skill_summary()
        assert stats["independent"] == stats["assisted"] == 0
        assert stats["asks"] == 1
        with sqlite3.connect(store.db_path) as db:
            db.execute("UPDATE skill_retry SET until_ts=0")
        assert asyncio.run(skills.SkillCoach().answer(ab, store, CASES[0][0], lambda: True)).source == "skill_unavailable"
        assert teach.await_count == 2
        assert store.skill_summary()["repeat_asks"] == 1


def test_websocket_and_catalog_gate(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "household.db")
    ab = family(tmp_path / "family.db")
    opts = {"public_method_enabled": True, "public_coach_enabled": True, "desktop_agent_enabled": False,
            "cloud_backend": "auto", "cloud_lookup_enabled": True, "cloud_turn_budget": 1}
    with (patch.object(RUNTIME, "store", store), patch.object(RUNTIME, "ab", ab),
          patch.object(RUNTIME.controls, "family_daily_mode", False),
          patch.object(RUNTIME, "skills", skills.SkillCoach()), patch.object(RUNTIME.controls, "cloud_mode", "hybrid"),
          patch.object(RUNTIME.controls, "cloud_backend", "auto"),
          patch.object(RUNTIME.controls, "cloud_lookup_enabled", True),
          patch.object(RUNTIME.meter, "cloud_calls_used", 0),
          patch("server.app._load_member_advanced_overrides", return_value={"child": opts}),
          patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
          patch.object(RUNTIME.router, "slow_reason", AsyncMock()) as slow,
          patch.object(skills, "teach", AsyncMock(side_effect=PLANS.__getitem__)) as teacher,
          patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFF", 1))),
          TestClient(app) as client):

        def turn(prompt: str, headers: dict | None = None) -> str:
            with client.websocket_connect("/ws/companion", headers=headers or {}) as ws:
                ws.receive_json()
                ws.send_json({"type": "text_turn", "text": prompt})
                decision = ""
                while (event := ws.receive_json())["type"] != "turn_done":
                    assert event["type"] != "error"
                    if event["type"] == "assistant_text":
                        decision = event["decision"]
                return decision

        assert client.get("/api/household/skills").status_code == 403
        auth = parent_headers()
        query = "清单去重：橘子、苹果、橘子"
        assert turn(query, auth) == "skill_unavailable"
        opts["public_skill_enabled"] = True
        assert turn(query) == "skill_unavailable"
        RUNTIME.controls.cloud_mode = "offline"
        assert turn(query, auth) == "skill_unavailable"
        RUNTIME.controls.cloud_mode = "hybrid"
        assert turn(query, auth) == "primary_skill"
        assert turn(CASES[0][0], auth) == "skill_unavailable"
        assert turn(query) == turn(query, auth) == "ab_skill"
        assert turn("你学会了什么") == "skill_catalog"
        teacher.assert_awaited_once_with("list")
        slow.assert_not_called()
        data = client.get("/api/household/skills", headers=auth).json()
        assert len(data["catalog"]) == 21
        assert data["member"]["attempts"] == 5 and data["public"]["attempts"] == 2
        assert data["member"]["independent"] == 1
        assert "橘子" not in str(data)


def test_expired_claim_cannot_release_new_owner(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "stats.db")
    key = skills.key_for("mic")
    assert store.claim_skill(key, "old")
    with sqlite3.connect(store.db_path) as db:
        db.execute("UPDATE skill_retry SET until_ts=0")
    assert store.claim_skill(key, "new")
    store.finish_skill(key, "old", False)
    assert not store.claim_skill(key, "third")


def test_list_labels_are_literal_and_nonempty() -> None:
    assert skills.valid_list("请柬、请柬、红茶")
    assert skills.valid_list("B-2,b_2")
    assert not skills.valid_list("茶、---")
    assert not skills.valid_list("___")
    assert skills.run_list([3, 4, 2, 5, 1], "关机、请柬、关机") == "关机、请柬"
