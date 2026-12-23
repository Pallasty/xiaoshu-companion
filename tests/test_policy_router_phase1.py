from __future__ import annotations

from conftest import parent_headers
import json
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.household_store import HouseholdStore
from server.router import (
    CognitiveRouter,
    RouteDecision,
    TurnInput,
    parse_fast_decision,
    resolve_dispatch_target,
)


def test_parse_fast_decision_four_tiers_and_handoff_brief() -> None:
    raw = json.dumps(
        {
            "route": "cloud",
            "tier": "cloud_flagship",
            "emotion": "thinking",
            "reply": "这个问题很深，小树仔细想一想哦！",
            "cloud_reason": "复杂多步数学应用题拆解",
            "handoff_brief": "小朋友问：把24块糖分给3个小朋友，每人还要多留2块，该怎么算？需要分步口语讲解。",
        },
        ensure_ascii=False,
    )
    dec = parse_fast_decision(raw, 180)
    assert dec.route == "cloud"
    assert dec.target_tier == "cloud_flagship"
    assert "24块糖" in dec.handoff_brief
    assert dec.cloud_reason == "复杂多步数学应用题拆解"

    # Backwards-compatible legacy output without explicit `tier`
    legacy = json.dumps({"route": "cloud", "emotion": "thinking", "reply": "让我想想哦！", "cloud_reason": "讲故事"})
    dec_legacy = parse_fast_decision(legacy, 120)
    assert dec_legacy.route == "cloud"
    assert dec_legacy.target_tier == "local_qwen4"
    assert dec_legacy.handoff_brief == ""

    # Direct fast_2b answer clears handoff_brief
    fast_raw = json.dumps({"tier": "fast_2b", "emotion": "happy", "reply": "你好呀！今天开心吗？", "handoff_brief": "ignored"})
    dec_fast = parse_fast_decision(fast_raw, 90)
    assert dec_fast.route == "local"
    assert dec_fast.target_tier == "fast_2b"
    assert dec_fast.handoff_brief == ""


def test_resolve_dispatch_target_auto_tiers_and_hard_guardrails() -> None:
    def _dec(tier: str, source: str = "mi50_fast") -> RouteDecision:
        return RouteDecision(
            route="local" if tier == "fast_2b" else "cloud",
            emotion="thinking",
            reply="让我想想哦！",
            card=None,
            cloud_reason="test",
            elapsed_ms=100,
            source=source,
            target_tier=tier,
        )

    # Auto mode: local_qwen4 does NOT burn cloud budget
    p_l1 = resolve_dispatch_target(
        _dec("local_qwen4"),
        configured_backend="auto",
        flagship_codex_model="gpt-6.3-astra",
        fast_codex_model="gpt-6.2-sol",
        cloud_mode="hybrid",
        cloud_budget_exhausted=False,
    )
    assert p_l1.backend == "local_qwen4"
    assert p_l1.counts_against_cloud_budget is False
    assert p_l1.allow_cloud_fallback is True

    # Auto mode: cloud_fast -> gpt-6.2-sol, cloud_flagship -> gpt-6.3-astra
    p_l2 = resolve_dispatch_target(
        _dec("cloud_fast"),
        configured_backend="auto",
        flagship_codex_model="gpt-6.3-astra",
        fast_codex_model="gpt-6.2-sol",
        cloud_mode="hybrid",
        cloud_budget_exhausted=False,
    )
    assert p_l2.backend == "codex_exec"
    assert p_l2.codex_model == "gpt-6.2-sol"
    assert p_l2.counts_against_cloud_budget is True

    p_l3 = resolve_dispatch_target(
        _dec("cloud_flagship"),
        configured_backend="auto",
        flagship_codex_model="gpt-6.3-astra",
        fast_codex_model="gpt-6.2-sol",
        cloud_mode="hybrid",
        cloud_budget_exhausted=False,
    )
    assert p_l3.backend == "codex_exec"
    assert p_l3.codex_model == "gpt-6.3-astra"

    # Hard guardrail 1: cloud budget exhausted in auto mode gracefully downgrades to local_qwen4
    p_budget = resolve_dispatch_target(
        _dec("cloud_flagship"),
        configured_backend="auto",
        flagship_codex_model="gpt-6.3-astra",
        fast_codex_model="gpt-6.2-sol",
        cloud_mode="hybrid",
        cloud_budget_exhausted=True,
    )
    assert p_budget.backend == "local_qwen4"
    assert p_budget.guardrail_reason == "budget_downgrade_to_local_qwen4"
    assert p_budget.allow_cloud_fallback is False

    # Hard guardrail 2: offline mode blocks all deep escalation
    p_off = resolve_dispatch_target(
        _dec("cloud_flagship"),
        configured_backend="auto",
        flagship_codex_model="gpt-6.3-astra",
        fast_codex_model="gpt-6.2-sol",
        cloud_mode="offline",
        cloud_budget_exhausted=False,
    )
    assert p_off.backend == "fast_2b"
    assert p_off.guardrail_reason == "offline_mode"


def test_handoff_brief_injected_into_cloud_messages() -> None:
    turn = TurnInput(
        text="它为什么冬天要睡觉呀？",
        member_id="child",
        member_name="小朋友",
        handoff_brief="指代消解：上一轮聊的是小刺猬，小朋友想知道刺猬为什么冬天会冬眠。",
    )
    msgs = CognitiveRouter._build_cloud_messages(turn, "科普冬眠")
    assert "小刺猬" in msgs[0]["content"]
    assert "上下文交接摘要" in msgs[0]["content"]


def test_routing_logs_store_and_api(tmp_path: Path) -> None:
    store = HouseholdStore(tmp_path / "routing.db")
    row_id = store.record_routing_log(
        session_id="s-1",
        member_id="child",
        member_role="child",
        user_text="讲一个月亮和小兔子的睡前故事",
        policy_mode="auto",
        proposed_tier="local_qwen4",
        resolved_backend="local_qwen4",
        resolved_model="qwen4",
        handoff_brief="给5岁小朋友讲温暖简短的月亮和小兔子睡前故事",
        fast_elapsed_ms=190,
        deep_elapsed_ms=3200,
        final_source="local_qwen4",
    )
    assert row_id > 0
    rows = store.list_routing_logs(member_id="child", limit=10)
    assert len(rows) == 1
    assert rows[0]["proposed_tier"] == "local_qwen4"
    assert "月亮" in rows[0]["handoff_brief"]

    with TestClient(app, headers=parent_headers()) as client:
        resp = client.get("/api/household/routing_logs?limit=5")
        assert resp.status_code == 200
        assert "logs" in resp.json()


def test_routing_feedback_interruption_and_rsi_reflection(tmp_path: Path) -> None:
    from scripts.rsi_reflect_routing import run_reflection

    db_path = tmp_path / "rsi.db"
    store = HouseholdStore(db_path)
    id1 = store.record_routing_log(
        session_id="s-1",
        member_id="child",
        member_role="child",
        user_text="为什么天空是蓝色的？",
        policy_mode="auto",
        proposed_tier="local_qwen4",
        resolved_backend="local_qwen4",
        resolved_model="qwen4",
        handoff_brief="给5岁小朋友科普天空为什么是蓝色",
        fast_elapsed_ms=220,
        deep_elapsed_ms=3100,
        final_source="local_qwen4",
    )
    id2 = store.record_routing_log(
        session_id="s-1",
        member_id="child",
        member_role="child",
        user_text="鸡兔同笼35个头94只脚怎么算？",
        policy_mode="auto",
        proposed_tier="cloud_fast",
        resolved_backend="codex_exec",
        resolved_model="gpt-6.2-sol",
        handoff_brief="鸡兔同笼奥数题分步拆解",
        fast_elapsed_ms=400,
        deep_elapsed_ms=9200,
        final_source="codex_exec",
    )

    assert store.set_routing_feedback(id1, label="good", note="讲得很生动") is True
    assert store.set_routing_feedback(id2, label="wrong_tier", note="应该用旗舰模型") is True
    assert store.mark_routing_interrupted(id2) is True

    summary = store.routing_feedback_summary()
    assert summary["total"] == 2
    assert summary["interrupted"] == 1
    assert summary["labels"]["good"] == 1
    assert summary["labels"]["wrong_tier"] == 1

    out_dir = tmp_path / "reflect_out"
    report = run_reflection(db_path=db_path, out_dir=out_dir, teacher="none")
    assert report["metrics"]["total_logs"] == 2
    assert report["metrics"]["interrupted"] == 1
    assert report["flagged_count"] == 1
    assert report["sft_draft_count"] == 1
    sft_lines = (out_dir / "sft_draft.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 1
    assert json.loads(sft_lines[0])["target_json"]["tier"] == "local_qwen4"

    # Also test REST feedback endpoint validation on live RUNTIME store
    live_id = RUNTIME.store.record_routing_log(
        session_id="api-test",
        member_id="child",
        member_role="child",
        user_text="测试反馈接口",
        policy_mode="auto",
        proposed_tier="fast_2b",
        resolved_backend="fast_2b",
    )
    with TestClient(app, headers=parent_headers()) as client:
        bad = client.post(f"/api/household/routing_logs/{live_id}/feedback", json={"label": "invalid_xyz"})
        assert bad.status_code == 400
        ok = client.post(f"/api/household/routing_logs/{live_id}/feedback", json={"label": "good"})
        assert ok.status_code == 200
        assert ok.json()["ok"] is True
        listing = client.get("/api/household/routing_logs?limit=5").json()
        assert "summary" in listing
