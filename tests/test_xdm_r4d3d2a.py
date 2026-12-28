"""D3D2A: independent task checks, mock-only capture and batch isolation."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts import benchmark_xdm_r4d3d2a as bench
from scripts import collect_xdm_r4d3d2a as adapter
from scripts import xdm_r4d3d2a as bank
from scripts.xdm_r4d3d1 import judge
from server.session_kernel import TurnScope

RUN = "a" * 32


@pytest.fixture(scope="module")
def data() -> dict[str, tuple[bank.Case, ...]]:
    return bank.partitions()


@pytest.fixture(scope="module")
def pilot(data: dict[str, tuple[bank.Case, ...]]) -> tuple[bank.Pair, ...]:
    return bank.schedule(data, "pilot")


def response(text: str = "false", finish: str = "stop") -> dict[str, Any]:
    msg = {"role": "assistant", "content": text, "reasoning_content": "not-recorded"}
    return {"model": "qwen4", "usage": {"prompt_tokens": 99, "completion_tokens": 4},
            "choices": [{"message": msg, "finish_reason": finish}]}


def test_default_is_offline_reproducible_and_non_executing() -> None:
    with patch("http.client.HTTPConnection", side_effect=AssertionError), patch.object(
        TurnScope, "issue", side_effect=AssertionError
    ), patch.object(TurnScope, "claim", side_effect=AssertionError):
        report = bench.report()
    assert report == json.loads((bench.ROOT / "benchmarks/xdm_r4d3d2a/results.json").read_text())
    assert report["unique_tasks"] == 512 and report["mode"] == "synthetic_transport_only"
    assert sum(p["calls"] for p in report["partitions"].values()) == 1024
    for part in report["partitions"].values():
        assert part["verified_controls"] == {k: part["calls"] // 2 for k in ("gain", "regression")}


def test_sources_templates_prompts_disjoint_and_family_order_balanced(data: dict) -> None:
    seen = {c.task.task_id for cases in bank.previous.partitions().values() for c in cases}
    sources, recipes = set(), set()
    for key, count in zip(bank.previous.SPLITS, (24, 8, 8, 16, 8), strict=True):
        cases = data[key]
        local = Counter(c.source for c in cases)
        tags = {c.recipe for c in cases}
        assert len(local) == count and set(local.values()) == {8}
        assert not sources.intersection(local) and not recipes.intersection(tags)
        sources.update(local)
        recipes.update(tags)
        pairs = bank.schedule(data, key)
        for family in bank.previous.FAMILIES:
            assert Counter(p.first for p in pairs if p.task.family == family) == {"off": count // 2, "on": count // 2}
        for case in cases:
            assert case.task.task_id not in seen
            seen.add(case.task.task_id)
    assert len(seen) == 552 and len(sources) == 64
    assert len({c.task.prompt.replace(c.source, "") for cases in data.values() for c in cases}) == 512
    with patch.dict(bank.BOOKS, {"stress": ("松林",)}), pytest.raises(ValueError):
        bank.partitions()


def test_independent_edge_answers(data: dict) -> None:
    # First scene: 11, 2, 1. Last book begins at index 56 (even), second scene has a cycle.
    fit = data["fit"]
    assert judge(fit[0].task, "56").correct
    assert judge(fit[2].task, '["P2","P3","P6"]').correct
    assert judge(fit[3].task, "false").correct
    assert judge(data["evaluation"][6].task, '{"reject":true}').correct
    stress = data["stress"]
    assert judge(stress[5].task, '{"site":"沙洲站1号仓","action":"reject","ticket":"W51-4"}').correct
    assert judge(stress[6].task, '{"reject":true}').correct
    assert not judge(stress[4].task, '[]').correct
    assert judge(stress[12].task, '[]').correct
    for cases in data.values():
        assert all(not judge(c.task, c.bad).correct for c in cases if c.task.family == "dag")


def test_pilot_is_not_an_extra_partition(data: dict, pilot: tuple) -> None:
    assert len(pilot) == len({p.task.family for p in pilot}) == 8
    assert Counter(p.first for p in pilot) == {"on": 4, "off": 4}
    assert {p.task.task_id for p in pilot} < {c.task.task_id for c in data["development"]}
    assert bank.schedule(data, "pilot") == pilot


def test_requests_are_stateless_and_do_not_leak_answers(pilot: tuple) -> None:
    send = Mock(return_value=response("<think>not-recorded</think>  false"))
    trace = list(adapter.capture(pilot, "pilot", "v1", RUN, send))
    assert len(trace) == send.call_count == 16 and "not-recorded" not in str(trace)
    for i, call in enumerate(send.call_args_list):
        body, = call.args
        pair = pilot[i // 2]
        assert body["messages"] == [{"role": "user", "content": pair.task.prompt}]
        assert body["max_tokens"] == 1024 and body["temperature"] == 0 and body["seed"] == 43042
        assert not body["cache_prompt"] and not body["stream"] and "tools" not in body
        on = pair.efforts[i % 2] == "on"
        assert body["chat_template_kwargs"]["enable_thinking"] is on
        assert body.get("reasoning_effort") == (None if on else "off")
    result = adapter.score(pilot, "pilot", "v1", trace)
    assert result["comparable"] == 8 and result["outcomes"] == {"final": 16}
    assert result["rows"][0]["off"]["completion_tokens"] == 4 and '"answer"' not in json.dumps(result)


def test_failure_denominators_and_malformed_completions(pilot: tuple) -> None:
    send = Mock(side_effect=[TimeoutError("secret"), OSError("secret"), response("secret", "length"),
                             response("<think>secret"), response("secret</think>42"), {"model": "wrong"},
                             response('bad prose 42'), response('{"x":1,"x":2}'), *[response()] * 8])
    lines = list(adapter.capture(pilot, "pilot", "v1", RUN, send))
    assert not any(w in str(lines) for w in ("secret", "prose", "not-recorded"))
    result = adapter.score(pilot, "pilot", "v1", lines)
    assert result["outcomes"] == {"timeout": 1, "transport": 1, "truncated": 1, "boundary": 2,
                                  "response": 1, "invalid_json": 2, "final": 8}
    assert result["comparable"] == 5 and result["unavailable"] == 3
    assert result["rows"][3]["cell"] == "both_wrong"
    assert all(row["delta_quality"] is None for row in result["rows"][:3])


def test_reject_metadata_drift_or_partial_trace_before_scoring(pilot: tuple) -> None:
    lines = list(adapter.capture(pilot, "pilot", "v1", RUN, Mock(return_value=response())))
    invalid = [lines[:-1], lines + lines[:1], [lines[1], lines[0], *lines[2:]]]
    for change in ({"seq": False}, {"build": "v2"}, {"run": "b" * 32}, {"reason": "timeout"},
                   {"completion_tokens": -1}, {"prompt_tokens": True}, {"extra": 1}):
        invalid.append([json.dumps({**json.loads(lines[0]), **change}), *lines[1:]])
    with patch("scripts.xdm_r4d3d1.judge", side_effect=AssertionError):
        for batch in invalid:
            with pytest.raises(ValueError):
                adapter.score(pilot, "pilot", "v1", batch)
        with pytest.raises(ValueError):
            adapter.score(pilot, "development", "v1", lines)
        with patch.dict(adapter.OPTIONS, {"temperature": 1}), pytest.raises(ValueError):
            adapter.score(pilot, "pilot", "v1", lines)


def test_fixed_loopback_no_redirect_or_credentials() -> None:
    with patch("http.client.HTTPConnection") as factory:
        conn = factory.return_value
        reply = conn.getresponse.return_value
        reply.status = 307
        with pytest.raises(OSError):
            adapter.local_qwen4({})
        factory.assert_called_once_with("127.0.0.1", 18082, timeout=120)
        conn.request.assert_called_once_with("POST", "/v1/chat/completions", b"{}", {"Content-Type": "application/json"})
        conn.close.assert_called_once()
        reply.status = 200
        reply.read.return_value = b"a" * 262145
        with pytest.raises(ValueError):
            adapter.local_qwen4({})
        reply.read.return_value = json.dumps(response()).encode()
        assert adapter.local_qwen4({}) == response()


def test_cli_requires_explicit_opt_in_private_file_and_no_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    trace = tmp_path / "sample.jsonl"
    options = ["--build", "build-1", "--trace", str(trace)]
    args = ["bench", "--collect", "pilot", *options]
    with patch.object(bench, "local_qwen4", return_value=response()) as send:
        with patch.object(sys, "argv", args), pytest.raises(SystemExit):
            bench.main()
        assert not trace.exists() and not send.called
        with patch.object(sys, "argv", ["bench", "--plan", "pilot"]):
            bench.main()
        assert json.loads(capsys.readouterr().out)["calls"] == 16 and not send.called
        with patch.object(sys, "argv", [*args, "--allow-local-qwen4"]):
            bench.main()
            assert trace.stat().st_mode & 0o777 == 0o600
            with pytest.raises(SystemExit):
                bench.main()
        assert send.call_count == 16
        capsys.readouterr()
        with patch.object(sys, "argv", ["bench", "--replay", "pilot", *options]):
            bench.main()
        assert json.loads(capsys.readouterr().out)["comparable"] == 8 and send.call_count == 16
