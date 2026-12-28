"""Offline checks for the pilot artifact; no private trace or live model required."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts import benchmark_xdm_r4d3d2b1 as audit
from scripts.collect_xdm_r4d3d2a import capture, plan
from scripts.xdm_r4d3d1 import CELLS, EFFORTS
from scripts.xdm_r4d3d2a import partitions


def _response(text: str) -> dict[str, Any]:
    return {"model": "qwen4", "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": text, "reasoning_content": "private-content"}}],
        "usage": {"prompt_tokens": 85, "completion_tokens": 33}}


def _trace(send: Any) -> list[str]:
    return list(capture(audit.frozen_pilot(), "pilot", "fixture", "a" * 32, send))


def test_checked_in_aggregates_reconstruct_from_public_rows() -> None:
    result = json.loads((audit.ROOT / "benchmarks/xdm_r4d3d2b1/results.json").read_text())
    pairs = audit.frozen_pilot()
    assert result["plan"] == plan(pairs, "pilot")
    counts = Counter(dict.fromkeys(CELLS.values(), 0))
    for pair, row in zip(pairs, result["rows"], strict=True):
        assert row["family"] == pair.task.family and row["first"] == pair.first
        assert row.keys() == {"family", "first", "cell", "off", "on"}
        for effort in EFFORTS:
            assert row[effort].keys() <= {
                "reason", "correct", "diagnostic", "latency_ms", "prompt_tokens", "completion_tokens"
            }
        expected = CELLS[row["off"]["correct"], row["on"]["correct"]]
        assert row["cell"] == expected
        counts[expected] += 1
    assert result["cells"] == dict(counts)
    for key, value in audit.summarize(result["rows"]).items():
        assert result[key] == value
    assert sum(result["paired"]["extra_ms_by_cell"].values()) == result["paired"]["delta_latency_ms"]["sum"]


def test_private_fields_do_not_reach_report_and_no_dispatch() -> None:
    with patch("http.client.HTTPConnection", side_effect=AssertionError):
        lines = _trace(Mock(return_value=_response('{"private-answer":"sensitive"}')))
        result = audit.report(iter(lines), "fixture")
    assert result["cells"]["both_wrong"] == 8
    public = json.dumps(result)
    for field in ("private-answer", "sensitive", "private-content", '"task_id"', '"answer"', '"run"', "a" * 32):
        assert field not in public


def test_diagnostic_does_not_rescore_wrapped_answers() -> None:
    by_prompt = {c.task.prompt: c for c in partitions()["development"]}

    def send(request: dict[str, Any]) -> dict[str, Any]:
        case = by_prompt[request["messages"][0]["content"]]
        if request["chat_template_kwargs"]["enable_thinking"]:
            return _response(case.good)
        if case.task.family == "condition":
            return _response(json.dumps({"x": case.task.target}))
        if case.task.family == "math":
            return _response(json.dumps({"x": case.task.target + 1}))
        if case.task.family == "tool":
            return _response(json.dumps({**case.task.target, "action": "unknown"}))
        return _response(case.good)

    result = audit.report(_trace(send), "fixture")
    assert result["cells"]["gain"] == 3
    for row in result["rows"]:
        expected = {"condition": "wrapped_match", "math": "wrapped_mismatch", "tool": "action_only"}
        if row["family"] in expected:
            assert row["off"]["diagnostic"] == expected[row["family"]]
            assert row["off"]["correct"] is False and row["on"]["correct"] is True


def test_incomplete_pair_and_missing_usage_have_distinct_denominators() -> None:
    good = _response("true")
    missing = _response("false")
    del missing["usage"]
    lines = _trace(Mock(side_effect=[TimeoutError(), good, missing, *[good] * 13]))
    result = audit.report(lines, "fixture")
    paired = result["paired"]
    assert paired["n"] == paired["delta_latency_ms"]["n"] == 7
    assert paired["unavailable"] == 1 and paired["delta_completion_tokens"]["n"] == 6
    assert result["review_flags"] == ["missing_completion_tokens", "missing_prompt_tokens", "timeout"]
    assert sum(a["attempted"] for a in result["all_attempts"].values()) == 16
    assert sum(a["completed"] for a in result["all_attempts"].values()) == 15


def test_unavailable_is_not_zero_and_malformed_json_is_wrong() -> None:
    lines = _trace(Mock(side_effect=[TimeoutError(), _response("not-json")] * 8))
    result = audit.report(lines, "fixture")
    assert result["paired"]["n"] == 0 and result["paired"]["unavailable"] == 8
    assert result["paired"]["delta_latency_ms"]["sum"] is None
    assert result["paired"]["delta_completion_tokens"]["median"] is None
    assert all(a["completed"] == 4 and a["correct"] == 0 for a in result["all_attempts"].values())
    assert "invalid_json" in result["review_flags"]


def test_reject_trace_and_plan_drift_before_reporting() -> None:
    lines = _trace(Mock(return_value=_response("false")))
    for altered in (lines[:-1], lines + lines[:1], lines[::-1]):
        with pytest.raises(ValueError):
            audit.report(altered, "fixture")
    with pytest.raises(ValueError):
        audit.report(lines, "other")
    with patch.dict(audit.PINS, {"scripts/xdm_r4d3d2a.py": "changed"}), pytest.raises(ValueError):
        audit.report(lines, "fixture")
    with patch.object(audit, "plan", return_value={}), pytest.raises(ValueError):
        audit.report(lines, "fixture")
