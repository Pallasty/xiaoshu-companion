"""Tests for 3 selectable cloud backends (codex_exec, kilo_autofree, grok_http),
host-controlled Agent tool loop, CODEX_HOME isolation, and AB op-log writeback.
"""

from __future__ import annotations

from conftest import parent_headers
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

_TMP_DIR = Path(tempfile.mkdtemp(prefix="xiaoshu_cloud_agent_test_"))
os.environ.setdefault("XIAOSHU_HOUSEHOLD_DB", str(_TMP_DIR / "household.db"))
os.environ.setdefault("XIAOSHU_AB_DB", str(_TMP_DIR / "ab_memory.db"))

from server.ab_bridge import AgentBridgeAdapter, FamilyMemoryItem
from server.app import RUNTIME, app
from server.cloud_agent import (
    HostToolExecutor,
    describe_cloud_backends,
    has_secret_env,
    normalize_cloud_backend,
    record_and_sync_op_logs,
    resolve_secret_env,
    run_openai_compatible_agent,
    verify_kilo_free_model,
)
from server.home_gateway import HomeControlGateway
from server.household_store import HouseholdStore
from server.onkyo_eiscp import OnkyoEiscpClient
from server.router import prepare_isolated_codex_home


def test_prepare_isolated_codex_home_blocks_mcp_inheritance(tmp_path: Path) -> None:
    fake_user_codex = tmp_path / "user_codex"
    fake_user_codex.mkdir()
    (fake_user_codex / "auth.json").write_text('{"token":"dummy"}', encoding="utf-8")
    (fake_user_codex / "config.toml").write_text(
        '[mcp_servers.agent-bridge]\ncommand = "/usr/bin/agent-bridge"\n',
        encoding="utf-8",
    )

    isolated = prepare_isolated_codex_home(
        isolated_home=tmp_path / "isolated_codex",
        user_codex_home=fake_user_codex,
    )
    cfg_text = (isolated / "config.toml").read_text(encoding="utf-8")
    assert 'sandbox_mode = "read-only"' in cfg_text
    assert "mcp_servers" not in cfg_text
    assert "agent-bridge" not in cfg_text
    assert (isolated / "auth.json").exists()


def test_secret_env_lookup_and_no_secret_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "machine.env"
    env_file.write_text('export XAI_API_KEY="xai-secret-test-value"\n', encoding="utf-8")
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    assert has_secret_env("XAI_API_KEY", machine_env_path=env_file) is True
    assert resolve_secret_env("XAI_API_KEY", machine_env_path=env_file) == "xai-secret-test-value"

    # describe_cloud_backends must never expose any secret value
    desc_json = json.dumps(describe_cloud_backends(), ensure_ascii=False)
    assert "xai-secret-test-value" not in desc_json
    assert normalize_cloud_backend("http") == "grok_http"
    assert normalize_cloud_backend("kilo_autofree") == "kilo_autofree"
    assert normalize_cloud_backend("unknown") == "codex_exec"


def test_verify_kilo_free_model_enforces_zero_cost() -> None:
    async def _run() -> None:
        catalog_payload = {
            "data": [
                {"id": "kilo-auto/free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "paid/model-x", "pricing": {"prompt": "0.001", "completion": "0.002"}},
            ]
        }

        def handler(request: httpx.Request) -> httpx.Response:
            assert "Authorization" not in request.headers
            return httpx.Response(200, json=catalog_payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ok_free, _ = await verify_kilo_free_model(
                "kilo-auto/free",
                models_url="https://ai-gateway.kilo.ai/api/v1/models",
                client=client,
                force_refresh=True,
            )
            ok_paid, reason_paid = await verify_kilo_free_model(
                "paid/model-x",
                models_url="https://ai-gateway.kilo.ai/api/v1/models",
                client=client,
            )
            ok_missing, reason_missing = await verify_kilo_free_model(
                "missing/model",
                models_url="https://ai-gateway.kilo.ai/api/v1/models",
                client=client,
            )

        assert ok_free is True
        assert ok_paid is False and "非零费用" in reason_paid
        assert ok_missing is False and "未找到" in reason_missing

    asyncio.run(_run())


class _FakeAbAdapter(AgentBridgeAdapter):
    def __init__(self) -> None:
        super().__init__(cli_bin="/nonexistent")
        self.saved_ops: list[dict[str, Any]] = []

    async def search_family_memories(
        self,
        *,
        query: str,
        allowed_scopes: list[str],
        limit: int = 5,
    ) -> list[FamilyMemoryItem]:
        return [
            FamilyMemoryItem(
                key="mem_1",
                scope=allowed_scopes[0],
                content="小朋友最喜欢恐龙和太空故事",
                tags=["family_memory"],
            )
        ]

    async def save_op_log(
        self,
        *,
        scope: str,
        backend: str,
        model: str,
        tool_name: str,
        summary: str,
        status: str = "ok",
        elapsed_ms: int = 0,
        tags: list[str] | None = None,
    ) -> tuple[bool, str]:
        key = f"op_test_{len(self.saved_ops) + 1}"
        self.saved_ops.append(
            {
                "key": key,
                "scope": scope,
                "backend": backend,
                "model": model,
                "tool_name": tool_name,
                "summary": summary,
                "status": status,
            }
        )
        return True, key


def test_host_tool_executor_whitelist_and_proposals(tmp_path: Path) -> None:
    async def _run() -> None:
        store = HouseholdStore(tmp_path / "hh.db")
        ab = _FakeAbAdapter()
        gw = HomeControlGateway(onkyo=OnkyoEiscpClient(host="127.0.0.1", port=1))

        executor = HostToolExecutor(
            ab=ab,
            store=store,
            home_gateway=gw,
            member_id="child",
            member_role="child",
            github_repos={"Pallasty/xiaoshu-companion"},
        )

        # 1. AB memory search returns only child + shared scopes (never parent)
        res_mem, step_mem = await executor.execute("ab_memory_search", {"query": "恐龙"})
        assert res_mem["ok"] is True
        assert "family:parent" not in res_mem["scopes"]
        assert step_mem.status == "ok"

        # 2. GitHub read rejects non-whitelisted repo
        res_gh, step_gh = await executor.execute("github_read", {"repo": "evil/private-repo", "action": "repo_info"})
        assert res_gh["ok"] is False
        assert step_gh.status == "rejected"

        # 3. Propose action queues a pending proposal instead of executing writes
        res_prop, step_prop = await executor.execute(
            "propose_action",
            {"kind": "family_memory", "title": "记住喜欢太空", "reason": "孩子多次提到", "payload": {"topic": "space"}},
        )
        assert res_prop["ok"] is True
        assert res_prop["status"] == "pending_parent_approval"
        assert step_prop.status == "ok"
        assert len(store.list_proposals(status="pending")) == 1

        # 4. Unknown / L2 tool is rejected
        res_bad, step_bad = await executor.execute("unlock_door", {})
        assert res_bad["ok"] is False
        assert step_bad.status == "rejected"

    asyncio.run(_run())


def test_openai_compatible_agent_tool_loop_and_ab_op_log_sync(tmp_path: Path) -> None:
    async def _run() -> None:
        store = HouseholdStore(tmp_path / "hh.db")
        ab = _FakeAbAdapter()
        executor = HostToolExecutor(
            ab=ab,
            store=store,
            home_gateway=None,
            member_id="child",
            member_role="child",
        )

        call_count = 0

        def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            body = json.loads(request.content.decode("utf-8"))
            if call_count == 1:
                assert "tools" in body
                return httpx.Response(
                    200,
                    json={
                        "model": "grok-3-mini",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "ab_memory_search",
                                                "arguments": json.dumps({"query": "恐龙"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    },
                )
            # Round 2 sees tool output and returns final JSON
            assert any(m.get("role") == "tool" for m in body["messages"])
            return httpx.Response(
                200,
                json={
                    "model": "grok-3-mini",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "emotion": "happy",
                                        "reply": "我记得你喜欢恐龙和太空，今天讲霸王龙吧！",
                                        "card_kind": "summary",
                                        "card_title": "恐龙小课堂",
                                        "card_points": ["霸王龙生活在白垩纪"],
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        }
                    ],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
            res = await run_openai_compatible_agent(
                api_url="https://api.x.ai/v1/chat/completions",
                model="grok-3-mini",
                messages=[{"role": "user", "content": "给我讲个我喜欢的故事"}],
                api_key="test-key",
                enable_tools=True,
                max_steps=3,
                tool_executor=executor,
                http_client=client,
            )

        assert call_count == 2
        assert res.reported_model == "grok-3-mini"
        assert len(res.op_steps) == 1
        assert res.op_steps[0].tool_name == "ab_memory_search"

        ids = await record_and_sync_op_logs(
            store=store,
            ab=ab,
            member_id="child",
            member_role="child",
            session_id="sess_1",
            backend="grok_http",
            model=res.reported_model,
            steps=res.op_steps,
            turn_summary="讲恐龙故事",
            turn_elapsed_ms=420,
        )
        assert len(ids) == 2  # 1 tool step + 1 cloud_turn summary
        ops = store.list_agent_ops(member_id="child")
        assert len(ops) == 2
        assert all(op["ab_synced"] for op in ops)
        assert len(ab.saved_ops) == 2
        assert all(op["scope"] == "family:member:child" for op in ab.saved_ops)

    asyncio.run(_run())


def test_openai_compatible_agent_tool_schema_fallback() -> None:
    async def _run() -> None:
        calls = 0

        def mock_handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls == 1:
                assert "tools" in body
                return httpx.Response(400, json={"error": "tools not supported by routed model"})
            assert "tools" not in body
            return httpx.Response(
                200,
                json={
                    "model": "stealth/free-model",
                    "choices": [{"message": {"role": "assistant", "content": '{"emotion":"happy","reply":"你好呀！"}'}}],
                },
            )

        executor = HostToolExecutor(ab=None, store=None, home_gateway=None, member_id="child", member_role="child")
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
            res = await run_openai_compatible_agent(
                api_url="https://ai-gateway.kilo.ai/api/v1/chat/completions",
                model="kilo-auto/free",
                messages=[{"role": "user", "content": "你好"}],
                enable_tools=True,
                max_steps=2,
                tool_executor=executor,
                http_client=client,
            )

        assert calls == 2
        assert res.tool_fallback is True
        assert res.reported_model == "stealth/free-model"
        assert any(s.tool_name == "tool_schema_fallback" for s in res.op_steps)

    asyncio.run(_run())


def test_parent_controls_switch_3_cloud_backends_and_agent_ops_api() -> None:
    orig_backend = RUNTIME.controls.cloud_backend
    try:
        with TestClient(app, headers=parent_headers()) as client:
            r1 = client.post("/api/parent/controls", json={"cloud_backend": "kilo_autofree"})
            assert r1.status_code == 200
            assert r1.json()["controls"]["cloud_backend"] == "kilo_autofree"
            assert set(r1.json()["cloud_backends"].keys()) == {
                "auto",
                "local_qwen4",
                "codex_exec",
                "freehand_cli",
                "cursor_cli",
                "kilo_autofree",
                "grok_http",
            }

            r2 = client.post("/api/parent/controls", json={"cloud_backend": "grok_http"})
            assert r2.status_code == 200
            assert r2.json()["controls"]["cloud_backend"] == "grok_http"

            r3 = client.post("/api/parent/controls", json={"cloud_backend": "codex_exec"})
            assert r3.status_code == 200
            assert r3.json()["controls"]["cloud_backend"] == "codex_exec"

            r_ops = client.get("/api/household/agent_ops?limit=10")
            assert r_ops.status_code == 200
            assert "ops" in r_ops.json()
    finally:
        RUNTIME.controls.cloud_backend = orig_backend


def test_local_qwen4_backend_is_selectable_and_keyless() -> None:
    assert normalize_cloud_backend("local_qwen4") == "local_qwen4"
    assert normalize_cloud_backend("qwen4") == "local_qwen4"
    backends = describe_cloud_backends()
    assert "local_qwen4" in backends
    info = backends["local_qwen4"]
    assert info["key_configured"] is False
    assert info["endpoint"].startswith("http://127.0.0.1:")


def test_extra_body_is_merged_into_openai_compatible_request() -> None:
    seen: list[dict] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen4",
                "choices": [{"message": {"role": "assistant", "content": "<think></think>你好呀"}}],
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as client:
            res = await run_openai_compatible_agent(
                api_url="http://127.0.0.1:18082/v1/chat/completions",
                model="qwen4",
                messages=[{"role": "user", "content": "你好"}],
                enable_tools=False,
                http_client=client,
                extra_body={"reasoning_effort": "off"},
            )
        assert seen[0]["reasoning_effort"] == "off"
        assert "<think" in res.raw_content or "你好" in res.raw_content

    asyncio.run(_run())


def test_codex_model_catalog_and_command_builder(tmp_path: Path) -> None:
    from server.cloud_agent import list_available_codex_models, normalize_codex_model
    from server.router import build_codex_exec_command

    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {"slug": "gpt-6.3-astra", "visibility": "list"},
                    {"slug": "gpt-6.2-sol", "visibility": "list"},
                    {"slug": "gpt-reserve", "visibility": "hide"},
                ]
            }
        ),
        encoding="utf-8",
    )
    models = list_available_codex_models(cache_path=cache)
    assert models == ["gpt-6.3-astra", "gpt-6.2-sol"]
    assert normalize_codex_model("gpt-6.3-astra") == "gpt-6.3-astra"
    assert normalize_codex_model("bad model; rm -rf") == "gpt-6.3-astra"

    cmd = build_codex_exec_command(
        out_file=tmp_path / "out.txt",
        codex_bin="/usr/bin/codex",
        model="gpt-6.3-astra",
        reasoning_effort="low",
    )
    assert "-m" in cmd and "gpt-6.3-astra" in cmd
    assert 'model_reasoning_effort="low"' in cmd


def test_parent_controls_can_switch_codex_model_and_local_qwen4() -> None:
    orig_backend = RUNTIME.controls.cloud_backend
    orig_model = RUNTIME.controls.codex_model
    try:
        with TestClient(app, headers=parent_headers()) as client:
            r = client.post(
                "/api/parent/controls",
                json={"cloud_backend": "codex_exec", "codex_model": "gpt-6.2-sol"},
            )
            assert r.status_code == 200
            data = r.json()
            assert data["controls"]["cloud_backend"] == "codex_exec"
            assert data["controls"]["codex_model"] == "gpt-6.2-sol"
            assert data["cloud_backends"]["codex_exec"]["model"] == "gpt-6.2-sol"
            assert "gpt-6.3-astra" in data["cloud_backends"]["codex_exec"]["available_models"]
    finally:
        RUNTIME.controls.cloud_backend = orig_backend
        RUNTIME.controls.codex_model = orig_model


def test_cursor_cli_backend_normalization_and_readonly_command() -> None:
    from server.router import build_cursor_cli_command

    assert normalize_cloud_backend("cursor_cli") == "cursor_cli"
    assert normalize_cloud_backend("cursor") == "cursor_cli"
    assert normalize_cloud_backend("cursor-agent") == "cursor_cli"

    cmd_auto = build_cursor_cli_command("你好", cursor_bin="/usr/bin/cursor-agent", model="auto")
    assert cmd_auto == ["/usr/bin/cursor-agent", "-p", "--trust", "--mode", "ask", "--output-format", "text", "你好"]

    cmd_model = build_cursor_cli_command("你好", cursor_bin="/usr/bin/cursor-agent", model="sonnet-4.5")
    assert "--model" in cmd_model and "sonnet-4.5" in cmd_model
    assert "--mode" in cmd_model and "ask" in cmd_model
