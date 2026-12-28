"""Phase 1 boundary checks using synthetic conversations and mocked devices."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from server import app as api
from server import role_workflows, router
from server.cloud_agent import HostToolExecutor
from server.family_mcp import FamilyMcpServer
from tests.test_daily_readonly_role_workflows import (
    admin, collect, connection, env, text_turn, voice_turn,  # noqa: F401
)


def configure(env, role="parent", **patch):
    _, headers = admin(env)
    response = env.client.post(f"/api/parent/advanced/role_workflows/{role}", headers=headers, json=patch)
    assert response.status_code == 200, response.text


def replies(events):
    return "\n".join(str(e.get("text") or "") for e in events if e["type"] == "assistant_text")


def memory_mocks(monkeypatch):
    personal = AsyncMock(return_value=("模拟记忆结果", "recall"))
    observe = Mock(return_value=None)
    nominate = AsyncMock(return_value="")
    monkeypatch.setattr(api, "personal_answer", personal)
    monkeypatch.setattr(api, "_observe_preference", observe)
    monkeypatch.setattr(api, "nominate", nominate)
    return personal, observe, nominate


@pytest.mark.parametrize("kind,retained", [("phone", True), ("pad", False)])
def test_unconfirmed_voice_does_not_persist_personal_history(env, monkeypatch, kind, retained):
    personal, observe, _ = memory_mocks(monkeypatch)
    monkeypatch.setattr(env.rt.controls, "onkyo_l1_enabled", True)
    token, _ = admin(env)
    with connection(env, "dad", kind) as ws:
        session = next(iter(env.rt.sessions.values()))
        text_turn(ws, "你好呀，今天过得怎么样")
        before_db = env.store.list_turns(member_id="dad")
        before_recent = list(env.rt.recent_turns)
        before_history = list(session.history)
        personal.reset_mock()
        observe.reset_mock()

        events = voice_turn(env, ws, "记住我喜欢科学", token=token)
        assert any(e.get("decision") == "identity_restricted" for e in events)
        if not retained:
            assert "原来的解锁仍然有效" not in replies(events)
        voice_turn(env, ws, "客厅静音", token=token)
        voice_turn(env, ws, "我们先检查家里有哪些设备。", token=token)

        personal.assert_not_awaited()
        observe.assert_not_called()
        env.control.assert_not_awaited()
        env.inventory.assert_awaited_once()
        assert env.store.list_turns(member_id="dad") == before_db
        assert list(env.rt.recent_turns) == before_recent
        if retained:
            assert session.history == before_history
            assert env.rt.verify_advanced_token(token) == "dad"
        else:
            assert session.history == []
            assert env.rt.verify_advanced_token(token) is None

        text_turn(ws, "我喜欢什么")
        personal.assert_awaited_once()
        assert len(env.store.list_turns(member_id="dad")) == len(before_db) + 1


def test_recognized_other_member_keeps_own_daily_access(env, monkeypatch):
    personal, _, _ = memory_mocks(monkeypatch)
    token, _ = admin(env)
    with connection(env, "dad") as ws:
        voice_turn(env, ws, "我喜欢什么", member="child", token=token)
        assert env.rt.verify_advanced_token(token) is None
    personal.assert_awaited_once()
    assert personal.await_args.args[2:4] == ("child", "child")


@pytest.mark.parametrize("member,role,workflow", [
    ("dad", "parent", "conversation"),
    ("child", "child", "conversation"),
    ("dad", "parent", "parent_assistant"),
])
def test_disabled_memory_blocks_direct_memory_operations(env, monkeypatch, member, role, workflow):
    personal, observe, nominate = memory_mocks(monkeypatch)
    configure(env, role, workflow=workflow, tools=[])
    with connection(env, member) as ws:
        for text in ("记住我喜欢科学", "我喜欢什么", "我不再喜欢科学了"):
            events = text_turn(ws, text)
            assert "未开放个人记忆" in replies(events)
        text_turn(ws, "我喜欢科学")
    personal.assert_not_awaited()
    observe.assert_not_called()
    nominate.assert_not_awaited()
    env.rt.ab.search_family_memories.assert_not_awaited()


def test_local_readonly_allows_memory_recall_but_not_writes(env, monkeypatch):
    personal, observe, _ = memory_mocks(monkeypatch)
    configure(env, workflow="local_readonly")
    with connection(env) as ws:
        events = text_turn(ws, "我喜欢什么")
        assert "模拟记忆结果" in replies(events)
        personal.assert_awaited_once()
        personal.reset_mock()
        for text in ("记住我喜欢科学", "我不再喜欢科学了"):
            events = text_turn(ws, text)
            assert "只能读取个人记忆" in replies(events)
        text_turn(ws, "我喜欢科学")
    personal.assert_not_awaited()
    observe.assert_not_called()


@pytest.mark.parametrize("workflow", ["conversation", "local_readonly"])
def test_restricted_workflow_blocks_direct_device_control(env, monkeypatch, workflow):
    monkeypatch.setattr(env.rt.controls, "onkyo_l1_enabled", True)
    duck = AsyncMock(return_value=True)
    monkeypatch.setattr(env.rt.controls, "onkyo_ducking_enabled", True)
    monkeypatch.setattr(env.rt.onkyo, "duck_living_room", duck)
    configure(env, workflow=workflow)
    with connection(env) as ws:
        events = text_turn(ws, "客厅静音")
        assert any(e.get("decision") == "workflow_restricted" for e in events)
        text_turn(ws, "帮我检查电脑目录", override_backend="codex_exec")
    env.control.assert_not_awaited()
    duck.assert_not_awaited()
    env.external.assert_not_awaited()


def test_default_workflow_preserves_enabled_device_control(env, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(env.rt.controls, "onkyo_l1_enabled", True)
    env.control.return_value = SimpleNamespace(ok=True, detail="")
    with connection(env) as ws:
        text_turn(ws, "客厅静音")
    env.control.assert_awaited_once()


def test_shared_browser_cannot_become_personal_by_changing_declaration(env):
    assert env.client.get("/").status_code == 200
    token, headers = admin(env)
    with connection(env, "dad", "pad") as ws:
        pass
    token, headers = admin(env)
    with connection(env, "dad", "phone", "study") as ws:
        voice_turn(env, ws, "你好呀", token=token)
        assert env.rt.verify_advanced_token(token) is None

        token, headers = admin(env)
        status = env.client.get("/api/parent/advanced/terminal_access", headers=headers).json()
        assert status["remembered_shared"] and status["can_reset"]
        assert env.client.post("/api/parent/advanced/terminal_access",
                               json={"reset_shared": True}).status_code == 403
        reset = env.client.post("/api/parent/advanced/terminal_access", headers=headers,
                                json={"reset_shared": True})
        assert reset.status_code == 200 and reset.json()["personal"]
        voice_turn(env, ws, "你好呀", token=token)
        assert env.rt.verify_advanced_token(token) == "dad"


def test_known_shared_terminal_id_cannot_claim_to_be_phone(env):
    token, _ = admin(env)
    with env.client.websocket_connect("/ws/companion") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "hello", "member_id": "dad", "body_id": "pad-f09cd2e4",
                      "satellite_kind": "phone", "room": "study"})
        collect(ws, ("member_updated", "member_prefs"))
        voice_turn(env, ws, "你好呀", token=token)
        assert env.rt.verify_advanced_token(token) is None


def test_daily_inventory_redacts_network_details_without_changing_gateway_data(env):
    raw = {
        "adapters": {
            "onkyo": {"model": "客厅安桥功放", "reachable": True, "host": "192.168.1.20",
                       "port": 60128, "mac": "AA:BB:CC:DD:EE:FF",
                       "zones": [{"name": "客厅", "power": True}]},
            "mqtt": {"configured": True, "broker": "192.168.1.30",
                       "detail": "已连接 192.168.1.30"},
            "home_assistant_mcp": {"endpoint": "http://192.168.1.99:8123/api/mcp",
                                     "detail": "连接失败 http://192.168.1.99:8123/api/mcp",
                                     "access_token": "synthetic-secret"},
        },
        "recent_audit": [{"actor": "dad"}],
    }
    env.inventory.return_value = raw
    with connection(env) as ws:
        overview = replies(text_turn(ws, "我们先检查家里有哪些设备。"))
        assert not env.calls
        text_turn(ws, "为什么家里的设备掉线了？")
    prompt = json.dumps(env.calls[-1]["messages"], ensure_ascii=False)
    assert "客厅安桥功放" in prompt
    for secret in ("192.168.1.20", "192.168.1.30", "192.168.1.99",
                   "AA:BB:CC:DD:EE:FF", "synthetic-secret", "recent_audit"):
        assert secret not in prompt and secret not in overview
    assert raw["adapters"]["onkyo"]["host"] == "192.168.1.20"


def test_invalid_gateway_response_is_reported_as_failure(env):
    env.inventory.return_value = ["unexpected"]
    with connection(env) as ws:
        overview = replies(text_turn(ws, "我们先检查家里有哪些设备。"))
        assert not env.calls
        text_turn(ws, "为什么家里的设备掉线了？")
    prompt = json.dumps(env.calls[-1]["messages"], ensure_ascii=False)
    assert "无法确认" in overview
    assert "家庭网关返回的数据格式无效" in prompt


def test_tool_revocation_applies_to_existing_executor(env):
    executor = HostToolExecutor(
        ab=env.rt.ab, store=env.store, home_gateway=env.rt.home_gateway,
        member_id="dad", member_role="parent",
        allowed_tools=frozenset(role_workflows.TOOL_LABELS),
        workflow_policy=lambda: api.load_role_workflow("parent"),
    )
    mcp = FamilyMcpServer(executor=executor, store=env.store, ab=None,
                          member_id="dad", member_role="parent")

    async def run():
        result, _ = await executor.execute("home_status", {})
        assert result["ok"]
        env.store.set_setting(role_workflows.SETTING_KEY, json.dumps({
            "parent": {**role_workflows.default_workflow("parent"), "workflow": "conversation"}
        }))
        result, step = await executor.execute("home_status", {})
        assert not result["ok"] and step.status == "rejected"
        listed = await mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed["result"]["tools"] == []

    asyncio.run(run())
    env.inventory.assert_awaited_once()


def test_computer_execution_requires_matching_member_token(env):
    other = env.rt.issue_advanced_token("mom")[0]
    own = env.rt.issue_advanced_token("dad")[0]
    with connection(env, "dad") as ws:
        text_turn(ws, "帮我检查电脑目录", advanced_token=other, override_backend="codex_exec")
        assert env.external.await_count == 1
        assert not env.external.await_args.kwargs["cli_params"]["agent_workspace_dir"]
        text_turn(ws, "帮我检查电脑目录", advanced_token=own, override_backend="codex_exec")
        assert env.external.await_args.kwargs["cli_params"]["agent_workspace_dir"]

        tools = [t for t in role_workflows.TOOL_LABELS if t != "parent_fs_write"]
        configure(env, tools=tools)
        text_turn(ws, "帮我检查电脑目录", advanced_token=own, override_backend="codex_exec")
        params = env.external.await_args.kwargs["cli_params"]
        assert params["codex_sandbox_mode"] == "read-only"
        assert not params["codex_trust_mcp"]


def test_private_local_failure_does_not_call_external_backend(env, monkeypatch):
    failed = AsyncMock(side_effect=RuntimeError("synthetic local failure"))
    monkeypatch.setattr(router, "run_openai_compatible_agent", failed)
    with connection(env) as ws:
        text_turn(ws, "我们先检查家里有哪些设备。", override_backend="codex_exec")
        failed.assert_not_awaited()
        text_turn(ws, "为什么家里的设备掉线了？", override_backend="codex_exec")
        configure(env, workflow="conversation")
        text_turn(ws, "你好呀", force_deep=True)
    assert failed.await_count == 2
    env.external.assert_not_awaited()
    env.search.assert_not_awaited()
