"""Synthetic turn races only: no real model, family services, TTS or devices."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import WebSocket

from server import app as api
from server.cloud_agent import HostToolExecutor, run_openai_compatible_agent
from server.household_store import MemberProfile
from server.router import DispatchPlan, RouteDecision
from server.session_kernel import CallState, TurnScope


def _executor(turn: TurnScope) -> HostToolExecutor:
    return HostToolExecutor(ab=None, store=None, home_gateway=None, member_id="child",
                            member_role="child", turn=turn)


def test_member_rebind_does_not_revive_old_executor() -> None:
    session = api.SessionRecord("s", member_id="child", turn_seq=5)
    old = session.turn
    executor = _executor(old)
    for member in ("other", "child"):
        api._bind_session_member(session, MemberProfile(member, member, "child", "", ""))
    assert session.turn_seq == 5 and session.owns(session.turn)
    assert not session.owns(old) and not session.owns(TurnScope("other", "child", 5))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(executor.execute("home_status", {}, call_id="x"))
    assert old.state("x") is None
    _, step = asyncio.run(_executor(session.turn).execute("parent_fs_write", {}, call_id="x"))
    assert step.status == "rejected"  # dispatch is not a permission grant


def test_cancel_before_late_tool_return(monkeypatch: pytest.MonkeyPatch) -> None:
    session = api.SessionRecord("s", member_id="child")
    old = session.turn
    executor = _executor(old)
    started = asyncio.Event()
    delivered: list[str] = []

    async def late_status() -> tuple[dict[str, Any], str]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert old.state("x") == CallState.UNKNOWN
            return {"ok": True}, "ok"  # non-cooperative upstream
        raise AssertionError("unexpected wakeup")

    async def dispatch() -> None:
        await executor.execute("home_status", {}, call_id="x")
        delivered.append("stale")

    async def scenario() -> None:
        session.active_task = asyncio.create_task(dispatch())
        await asyncio.wait_for(started.wait(), timeout=1)
        assert old.state("x") == CallState.CLAIMED
        _, duplicate = await executor.execute("home_status", {}, call_id="x")
        assert duplicate.status == "rejected"
        await api._cancel_active_turn(session)

    monkeypatch.setattr(executor, "_tool_home_status", late_status)
    monkeypatch.setattr(api.RUNTIME.router, "cancel_session_slow_path", AsyncMock())
    asyncio.run(scenario())
    assert not delivered and old.state("x") == CallState.UNKNOWN
    assert session.turn_seq == 1 and session.active_task is None and session.owns(session.turn)


def test_host_exception_never_reissues_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = TurnScope("s", "child", 1)
    executor = _executor(turn)
    status = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(executor, "_tool_home_status", status)
    _, missing = asyncio.run(executor.execute("home_status", {}))
    assert missing.status == "rejected"
    with pytest.raises(TimeoutError):
        asyncio.run(executor.execute("home_status", {}, call_id="x"))
    _, step = asyncio.run(executor.execute("home_status", {}, call_id="x"))
    assert step.status == "rejected" and turn.state("x") == CallState.UNKNOWN
    status.assert_awaited_once()


def test_duplicate_calls_are_paired_but_never_redispatched(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = TurnScope("s", "child", 1)
    executor = _executor(turn)
    status = AsyncMock(return_value=({"ok": True}, "ok"))
    monkeypatch.setattr(executor, "_tool_home_status", status)
    call = {"id": "once", "type": "function", "function": {"name": "home_status", "arguments": "{}"}}

    def model(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        for assistant, result in zip(messages[::2], messages[1::2], strict=True):
            assert assistant["tool_calls"] == [call]
            assert result["role"] == "tool" and result["tool_call_id"] == "once"
        msg = {"tool_calls": [call, call]} if len(messages) < 4 else {"content": "done"}
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
            result = await run_openai_compatible_agent(
                api_url="https://fake.invalid", model="fake", messages=[], http_client=client,
                tool_executor=executor,
            )
        assert [step.status for step in result.op_steps] == ["ok", "rejected"]
        assert result.raw_content == "done"

    asyncio.run(scenario())
    status.assert_awaited_once()
    assert turn.state("once") == CallState.COMPLETED


@pytest.mark.parametrize("streaming", [False, True])
def test_tts_revoke_between_messages(monkeypatch: pytest.MonkeyPatch, streaming: bool) -> None:
    session = api.SessionRecord("s")
    ws = Mock(spec=WebSocket)
    sent: list[str] = []

    async def send(payload: dict[str, Any]) -> None:
        sent.append(payload["type"])
        if payload["type"] == ("assistant_delta" if streaming else "state"):
            session.advance_turn()

    async def scenario() -> None:
        if streaming:
            pipeline = api._StreamingTtsPipeline(ws, session, 0)
            await pipeline.enqueue_sentence("你好。")
            await pipeline.finish()
            pipeline.cancel()
        else:
            await api._stream_tts_reply(ws, session, 0, "你好。", "happy", force=True)

    ws.send_json = send
    monkeypatch.setattr(api.RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"fake", 2)))
    asyncio.run(scenario())
    assert sent == (["state", "assistant_delta"] if streaming else ["state"])


@pytest.mark.parametrize("revoke_at", ["model", "organizing", "log", "never"])
def test_deep_turn_commit_boundaries(monkeypatch: pytest.MonkeyPatch, revoke_at: str) -> None:
    session = api.SessionRecord("s", member_id="child")
    turn = session.turn
    runtime = api.RUNTIME
    ws = Mock(spec=WebSocket)
    sent: list[str] = []
    proposal = Mock(return_value=Mock(to_dict=Mock(return_value={})))

    async def send(payload: dict[str, Any]) -> None:
        sent.append(payload["type"])
        if revoke_at == "organizing" and payload.get("stage") == "organizing":
            session.advance_turn()

    async def model(*args: Any, **kwargs: Any) -> RouteDecision:
        assert kwargs["tool_executor"].turn is turn
        if revoke_at == "model":
            session.advance_turn()
        return RouteDecision("cloud", "happy", "合成回答", None, "", 1, "local_qwen4",
                             proposal={"title": "合成提案"})

    async def sync(**kwargs: Any) -> None:
        if revoke_at == "log":
            session.advance_turn()

    ws.send_json = send
    monkeypatch.setattr(runtime.controls, "family_daily_mode", True)
    monkeypatch.setattr(runtime.controls, "onkyo_l1_enabled", False)
    monkeypatch.setattr(runtime.store, "get_member", Mock(return_value=MemberProfile("child", "child", "child", "", "")))
    monkeypatch.setattr(runtime.store, "record_routing_log", Mock(return_value=1))
    monkeypatch.setattr(runtime.store, "create_proposal", proposal)
    monkeypatch.setattr(runtime.router, "slow_reason", model)
    monkeypatch.setattr(runtime.router, "fast_decide", AsyncMock(return_value=RouteDecision(
        "cloud", "happy", "", None, "", 1, "fake")))
    monkeypatch.setattr(api, "resolve_dispatch_target", Mock(return_value=DispatchPlan("local_qwen4")))
    monkeypatch.setattr(api, "record_and_sync_op_logs", sync)
    monkeypatch.setattr(api, "_stream_tts_reply", AsyncMock())
    monkeypatch.setattr(api, "_record_turn_summary", Mock(return_value=1))
    try:
        asyncio.run(api._handle_turn(ws, session, 0, raw_text="你好呀"))
    except asyncio.CancelledError:
        assert revoke_at == "organizing" and session.turn_seq == 1
    assert not turn.active and "error" not in sent
    assert ("turn_done" in sent) == (revoke_at == "never")
    assert proposal.call_count == int(revoke_at == "never")
    if revoke_at in ("model", "organizing"):
        assert not session.history and not session.last_reply and "assistant_text" not in sent
    else:
        assert session.last_reply == "合成回答" and len(session.history) == 2


def test_late_private_memory_after_same_turn_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    session = api.SessionRecord("s", member_id="child")
    runtime = api.RUNTIME
    ws = Mock(spec=WebSocket)
    child = MemberProfile("child", "A", "child", "", "")
    other = MemberProfile("other", "B", "child", "", "")

    async def lookup(*args: Any, **kwargs: Any) -> tuple[str, str]:
        api._bind_session_member(session, other)
        api._bind_session_member(session, child)
        return "旧成员的记忆", "personal"

    memory = AsyncMock(side_effect=lookup)
    monkeypatch.setattr(runtime.controls, "family_daily_mode", True)
    monkeypatch.setattr(runtime.controls, "onkyo_l1_enabled", False)
    monkeypatch.setattr(runtime.store, "get_member", Mock(return_value=child))
    monkeypatch.setattr(runtime.skills, "answer", AsyncMock(return_value=None))
    monkeypatch.setattr(runtime.methods, "answer", AsyncMock(return_value=None))
    monkeypatch.setattr(api, "nominate", AsyncMock(return_value=""))
    monkeypatch.setattr(api, "personal_answer", memory)
    monkeypatch.setattr(api, "_stream_tts_reply", AsyncMock())
    asyncio.run(api._handle_turn(ws, session, 0, raw_text="我喜欢什么？"))
    memory.assert_awaited_once()
    assert session.turn_seq == 0 and session.owns(session.turn)
    assert not session.history and not session.last_reply
    assert [call.args[0]["type"] for call in ws.send_json.await_args_list] == ["state"]


def test_revoke_before_tool_schema_fallback() -> None:
    turn = TurnScope("s", "child", 1)
    requests = 0

    def model(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        turn.close()
        return httpx.Response(422)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
            await run_openai_compatible_agent(
                api_url="https://fake.invalid", model="fake", messages=[], http_client=client,
                tool_executor=_executor(turn),
            )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario())
    assert requests == 1
