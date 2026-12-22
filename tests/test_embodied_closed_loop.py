"""Tests for Stage 1 (two-frame temporal vision comparison) and Stage 2 (PyRUA recovery & step-level supervision)."""

from __future__ import annotations

import base64
from pathlib import Path

from server.cloud_agent import AgentOpStep, classify_step_and_recovery
from server.household_store import HouseholdStore
from server.vision import VisionFrame, build_openai_multimodal_content, describe_frame_sequence


def _dummy_frame(tag: str, ts_ms: int) -> VisionFrame:
    return VisionFrame(
        b64=base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii"),
        mime_type="image/jpeg",
        ts_ms=ts_ms,
        tag=tag,
    )


def test_two_frame_temporal_comparison_framing() -> None:
    f1 = _dummy_frame("before", 1_000)
    f2 = _dummy_frame("after", 6_500)
    note = describe_frame_sequence([f1, f2])
    assert "操作前/画面1" in note
    assert "操作后/画面2" in note
    assert "5.5 秒" in note

    parts = build_openai_multimodal_content("看看哪里变了", [f1, f2])
    assert isinstance(parts, list)
    assert len(parts) == 3
    assert parts[0]["type"] == "image_url"
    assert parts[1]["type"] == "image_url"
    assert "看看哪里变了" in parts[2]["text"]


def test_single_frame_framing_backward_compatible() -> None:
    f1 = _dummy_frame("snap", 1_000)
    assert describe_frame_sequence([f1]) == "（附带 1 张现场画面）"


def test_classify_step_and_recovery_decouples_step_quality_and_blocks_blind_retry() -> None:
    steps: list[AgentOpStep] = []

    # 1. Valid read-only observation
    q1, tw1, h1 = classify_step_and_recovery(
        tool_name="ab_memory_search",
        args_summary='{"query":"作业"}',
        result={"ok": True, "count": 2, "items": [{"content": "a"}, {"content": "b"}]},
        status="ok",
        prior_steps=steps,
    )
    assert q1 == "valid_observation" and tw1 == 1 and h1 == ""
    steps.append(AgentOpStep("ab_memory_search", '{"query":"作业"}', "ok", "ok", 12, q1, tw1, h1))

    # 2. Blind duplicate retry with identical args -> redundant_retry + train_worth=0
    q2, tw2, h2 = classify_step_and_recovery(
        tool_name="ab_memory_search",
        args_summary='{"query":"作业"}',
        result={"ok": True, "count": 2},
        status="ok",
        prior_steps=steps,
    )
    assert q2 == "redundant_retry" and tw2 == 0 and "盲目重试" in h2
    steps.append(AgentOpStep("ab_memory_search", '{"query":"作业"}', "dup", "ok", 10, q2, tw2, h2))

    # 3. Failed tool call -> failed + train_worth=0 + recovery hint
    q3, tw3, h3 = classify_step_and_recovery(
        tool_name="github_read",
        args_summary='{"repo":"foo/bar"}',
        result={"ok": False, "error": "仓库不在白名单内"},
        status="rejected",
        prior_steps=steps,
    )
    assert q3 == "failed" and tw3 == 0 and "禁止重试" in h3
    steps.append(AgentOpStep("github_read", '{"repo":"foo/bar"}', "rej", "rejected", 5, q3, tw3, h3))

    # 4. Subsequent adjusted valid call -> recovery + train_worth=1
    q4, tw4, h4 = classify_step_and_recovery(
        tool_name="kid_encyclopedia",
        args_summary='{"topic":"火山"}',
        result={"ok": True, "summary": "火山喷发原理"},
        status="ok",
        prior_steps=steps,
    )
    assert q4 == "recovery" and tw4 == 1 and h4 == ""


def test_household_store_persists_step_quality_and_train_worth(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "household.db")
    op_id = store.record_agent_op(
        member_id="dad",
        session_id="s1",
        backend="local_qwen4",
        model="qwen4",
        tool_name="ab_memory_search",
        args_summary='{"query":"天气"}',
        result_summary='{"ok":true}',
        status="ok",
        elapsed_ms=42,
        step_quality="recovery",
        train_worth=1,
        recovery_hint="已切换关键词恢复",
    )
    assert op_id > 0
    ops = store.list_agent_ops(member_id="dad", limit=5)
    assert len(ops) == 1
    assert ops[0]["step_quality"] == "recovery"
    assert ops[0]["train_worth"] == 1
    assert ops[0]["recovery_hint"] == "已切换关键词恢复"
