"""Offline integration tests: no live login, network service or external model."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from conftest import parent_headers
from server import cloud_agent, router
from server.app import RUNTIME, ParentControls, app
from server.freehand_auth import FreehandAuth, _run_cli, resolve_freehand_auth, with_freehand_auth
from server.household_store import HouseholdStore
from server.router import CognitiveRouter, TurnInput, build_freehand_cli_command


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    binary = tmp_path / "freehand"
    settings = replace(router.SETTINGS, freehand_bin=str(binary), runtime_dir=tmp_path / "runtime")
    monkeypatch.setattr(router, "SETTINGS", settings)
    monkeypatch.setattr(cloud_agent, "SETTINGS", settings)
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "personal"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-api-key")
    monkeypatch.setenv("FREEHAND_SESSION", "personal-session")
    monkeypatch.setenv("XIAOSHU_MCP_MEMBER_ID", "private-id")
    binary.write_text(f"#!{sys.executable}\n", encoding="utf-8")
    binary.chmod(0o700)
    return binary


def test_controls_member_gate_and_metadata(fake_cli: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RUNTIME, "controls", ParentControls())
    monkeypatch.setattr(RUNTIME, "store", HouseholdStore(fake_cli.parent / "test.db"))
    client = TestClient(app)
    payload = {"cloud_backend": "freehand", "freehand_model": "gpt-6.1-sol",
               "freehand_effort": "high", "freehand_timeout_s": 999}
    assert client.post("/api/parent/controls", json=payload).status_code == 403
    headers = parent_headers()
    response = client.post("/api/parent/controls", json=payload, headers=headers)
    assert response.status_code == 200
    assert "test-only-api-key" not in response.text
    info = response.json()
    assert info["controls"]["cloud_backend"] == "freehand_cli"
    metadata = info["cloud_backends"]["freehand_cli"]
    assert metadata["ready"] and metadata["model"] == "gpt-6.1-sol"
    assert metadata["reasoning_effort"] == "high" and metadata["timeout_s"] == 180
    saved = json.loads(RUNTIME.store.get_setting("cli_params_json", ""))
    assert saved["freehand_effort"] == "high" and saved["freehand_timeout_s"] == 180
    res = client.post("/api/parent/controls", headers=headers,
                      json={"freehand_model": "--resume", "freehand_effort": "bad"})
    assert res.json()["controls"]["freehand_model"] == "gpt-6.1-sol"
    for backend in ("auto", "freehand_cli"):
        res = client.post("/api/parent/advanced/member_policies/child", headers=headers,
                          json={"cloud_backend": backend, "desktop_agent_enabled": False})
        assert res.json()["policy"]["resolved_cloud_backend"] == "local_qwen4"


def test_freehand_command_and_dispatch() -> None:
    assert build_freehand_cli_command(freehand_bin="freehand") == ["freehand", "-p", "-", "--effort", "low"]
    for mode, exhausted, target in [("hybrid", False, "freehand_cli"), ("offline", False, "fast_2b"),
                                    ("hybrid", True, "fast_2b")]:
        plan = router.resolve_dispatch_target(
            router.RouteDecision("cloud", "thinking", "", None, "test", 0, "test"),
            configured_backend="freehand_cli", flagship_codex_model="flagship", fast_codex_model="fast",
            cloud_mode=mode, cloud_budget_exhausted=exhausted,
        )
        assert plan.backend == target
        assert plan.counts_against_cloud_budget == (target == "freehand_cli")


def test_freehand_headless_subprocess_and_cleanup(fake_cli: Path) -> None:
    with fake_cli.open("a", encoding="utf-8") as script:
        script.write('''
import json, os, sys, shutil
from pathlib import Path
assert sys.argv[1:] == ["-p", "-", "--effort", "medium", "--model", "gpt-6.1-sol"]
assert not shutil.which("bash") and not shutil.which("sh")
assert "FREEHAND_SESSION" not in os.environ and "XIAOSHU_MCP_MEMBER_ID" not in os.environ
assert os.environ["OPENAI_API_KEY"] == "test-only-api-key"
profile = Path(os.environ["FREEHAND_HOME"])
assert json.loads((profile / "config.json").read_text()) == {"hooks": {"pre_bash": ["exit 1"]}}
assert not list(Path.cwd().iterdir())
text = sys.stdin.read()
assert "测试问题" in text and "仅限文本" in text
assert not any(item in text for item in ("上一轮", "家庭私事", "名字哨兵", "语气哨兵", "路由哨兵", "交接哨兵"))
assert "xiaoshu_family" not in text and "private.png" not in text
Path(__file__).with_name("workdir").write_text(str(Path.cwd()))
print("progress, not an answer", file=sys.stderr)
print(json.dumps({"emotion":"happy", "reply":"你好呀！", "card_title":"小卡片", "card_points":["要点"], "memory_note":"不可记忆", "proposal":{"kind":"family_memory", "title":"提议"}}))
''')
    agent = CognitiveRouter()
    result = asyncio.run(agent.slow_reason(
        "test", TurnInput("测试问题", history=[{"role": "user", "content": "上一轮"}],
                          allow_cloud_vision=True, image_paths=["private.png"], member_name="名字哨兵",
                          custom_tone_note="语气哨兵", memory_snippets=["家庭私事"],
                          handoff_brief="交接哨兵"), reason="路由哨兵",
        backend="freehand_cli", cli_params={"freehand_model": "gpt-6.1-sol", "freehand_effort": "medium",
                                           "agent_workspace_dir": str(fake_cli.parent), "codex_trust_mcp": True},
    ))
    assert result.source == "freehand_cli" and result.reported_model == "gpt-6.1-sol"
    assert not result.memory_note and not result.proposal
    assert result.reply == "你好呀！" and result.card and result.card.title == "小卡片"
    assert not Path(fake_cli.with_name("workdir").read_text()).exists()
    assert not agent._active_procs


@pytest.mark.parametrize(("exit_code", "reason"), [(0, "invalid_reply"), (1, "exit_1"), (2, "config_error")])
def test_freehand_failures_hide_diagnostics(fake_cli: Path, exit_code: int, reason: str) -> None:
    with fake_cli.open("a", encoding="utf-8") as script:
        script.write(f'import sys\nprint("sensitive")\nprint("sensitive", file=sys.stderr)\nsys.exit({exit_code})\n')
    result = asyncio.run(CognitiveRouter().slow_reason("s", TurnInput("hi"), backend="freehand_cli"))
    assert result.source == "fallback" and result.cloud_reason == f"freehand_cli_{reason}"
    assert "sensitive" not in str(result)


def test_freehand_prefers_native_store_and_isolates_home(fake_cli: Path) -> None:
    local = fake_cli.parent / "personal"
    runtime = router.SETTINGS.runtime_dir
    dedicated = runtime / "freehand"
    for folder in (local, dedicated):
        folder.mkdir(parents=True)
        (folder / "auth.json").write_text('{"api_keys":{"OPENAI_API_KEY":"saved-secret"}}')
    (local / "config.json").write_text('{"mcp_servers":{"personal":{}}}')
    assert resolve_freehand_auth(runtime) == FreehandAuth("local_api_key", local)
    login = {"active": "user", "accounts": {"user": {"refresh_token": "test-refresh", "plan_usage": True}},
             "api_keys": {"OPENAI_API_KEY": "saved-secret"}}
    (local / "auth.json").write_text(json.dumps(login))
    credential = resolve_freehand_auth(runtime)
    assert credential == FreehandAuth("local_chatgpt", local)
    metadata = cloud_agent.describe_cloud_backends()["freehand_cli"]
    assert metadata["ready"] and metadata["auth_source"] == "local_chatgpt"
    assert "auth_source" not in cloud_agent.describe_cloud_backends(public=True)["freehand_cli"]
    env = router._freehand_env(fake_cli.parent / "turn", credential)
    isolated = Path(env["FREEHAND_HOME"])
    assert isolated != local and not (isolated / "auth.json").exists()
    assert "mcp_servers" not in (isolated / "config.json").read_text()
    assert "OPENAI_API_KEY" not in env
    cmd = with_freehand_auth([str(fake_cli), "-p", "-"], credential)
    assert cmd[-3:] == [str(local), "-p", "-"]
    for secret in ("saved-secret", "test-refresh", "test-only-api-key"):
        assert secret not in str((metadata, cmd, env))
    (local / "auth.json").write_text("{}")
    assert resolve_freehand_auth(runtime) == FreehandAuth("dedicated_api_key", dedicated)
    (dedicated / "auth.json").write_text("invalid")
    assert resolve_freehand_auth(runtime) == FreehandAuth("environment")


def test_freehand_native_store_refresh_uses_original_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = tmp_path / "personal"
    local.mkdir()
    isolated = tmp_path / "turn"
    auth = ModuleType("auth")
    runtime = ModuleType("freehand.runtime")
    cli = ModuleType("freehand.cli")

    class FakeStore:
        def __init__(self, root: Path | None = None) -> None:
            self.root = root or isolated

    def fake_main(args: list[str]) -> int:
        assert args == ["-p", "-"]
        assert auth.Store(isolated).root == isolated
        root = auth.Store().root
        assert root == local
        (root / "refresh.tmp").write_text("rotated")
        (root / "refresh.tmp").replace(root / "auth.json")
        return 0

    auth.Store = FakeStore
    runtime.auth = auth
    cli.main = fake_main
    monkeypatch.setitem(sys.modules, "freehand.runtime", runtime)
    monkeypatch.setitem(sys.modules, "freehand.cli", cli)
    assert _run_cli(local, ["-p", "-"]) == 0
    assert (local / "auth.json").read_text() == "rotated"
    assert not isolated.exists()


def test_freehand_missing_credentials_or_executable(fake_cli: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    spawn = Mock(side_effect=AssertionError("no process should start"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    metadata = cloud_agent.describe_cloud_backends()["freehand_cli"]
    assert not metadata["ready"] and metadata["installed"] and metadata["auth_source"] == "missing"
    result = asyncio.run(CognitiveRouter().slow_reason("s", TurnInput("hi"), backend="freehand"))
    assert result.cloud_reason == "freehand_cli_auth_required" and "freehand login" in result.reply
    spawn.assert_not_called()
    fake_cli.unlink()
    result = asyncio.run(CognitiveRouter().slow_reason("s", TurnInput("hi"), backend="freehand"))
    assert result.cloud_reason == "missing_freehand_bin"


@pytest.mark.parametrize("exc", [asyncio.TimeoutError, asyncio.CancelledError])
def test_freehand_interrupt(fake_cli: Path, monkeypatch: pytest.MonkeyPatch, exc: type[BaseException]) -> None:
    proc = AsyncMock(returncode=None)
    proc.terminate = lambda: setattr(proc, "returncode", -15)
    proc.communicate.side_effect = exc
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    agent = CognitiveRouter()
    coro = agent.slow_reason("s", TurnInput("hi"), backend="freehand_cli")
    if exc is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(coro)
    else:
        assert asyncio.run(coro).cloud_reason == "freehand_cli_timeout"
    assert proc.returncode == -15 and not agent._active_procs
