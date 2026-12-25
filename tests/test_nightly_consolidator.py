"""Isolated unit tests for Wave 4B nightly local-Qwen4 family memory consolidator."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from server.bitemporal_memory import BitemporalFamilyMemory, EvidenceAccumulator
from server.nightly_consolidator import (
    NightlyFamilyMemoryConsolidator,
    NightlyProposalDraft,
    validate_local_qwen4_url,
)


class _RecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://127.0.0.1:18082/v1", True),
        ("http://localhost:18082/v1", True),
        ("http://[::1]:18082/v1", True),
        ("https://api.openai.com/v1", False),
        ("http://192.168.1.50:18082/v1", False),
        ("http://user:pass@127.0.0.1:18082/v1", False),
        ("http://127.0.0.1/v1", False),
        ("", False),
    ],
)
def test_validate_local_qwen4_url_is_strictly_loopback_only(url: str, expected: bool) -> None:
    ok, _ = validate_local_qwen4_url(url)
    assert ok is expected


def test_non_loopback_url_makes_zero_http_calls_and_degrades(tmp_path: Path) -> None:
    db_path = tmp_path / "family_household.db"
    bt = BitemporalFamilyMemory(db_path)
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我喜欢恐龙",
        t_valid_from=1_700_000_000,
        now=1_700_000_000,
    )
    transport = _RecordingTransport(lambda req: httpx.Response(200, json={}))
    cons = NightlyFamilyMemoryConsolidator(
        db_path,
        local_qwen4_url="https://api.openai.com/v1",
        transport=transport,
        clock=lambda: 1_700_000_000 + 60 * 86400,
    )
    report = asyncio.run(cons.run(use_local_qwen4=True))
    assert len(transport.requests) == 0
    assert report.qwen4_used is False
    assert report.qwen4_degraded is True
    assert report.qwen4_reason.startswith("local_url_rejected:")
    # Deterministic stale proposal still generated
    assert any(p.kind == "flag_stale_fact" for p in report.proposals)
    assert report.auto_writes_performed == 0


def test_deterministic_proposals_and_zero_auto_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "family_household.db"
    t0 = 1_700_000_000
    bt = BitemporalFamilyMemory(db_path)
    # 1) Stale fact + growth transition on "恐龙"
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我喜欢霸王龙",
        t_valid_from=t0,
        now=t0,
    )
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="恐龙",
        content="我更喜欢三角龙",
        t_valid_from=t0 + 100,
        now=t0 + 100,
    )
    # 2) Two distinct verbatim observations on "天文" ready for promotion review
    ev = EvidenceAccumulator(db_path, min_distinct_evidence=2)
    v1 = ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我喜欢看天文",
        now=t0 + 200,
    )
    v2 = ev.observe(
        scope="family:member:parent",
        role="parent",
        mode="stable",
        category="interest",
        utterance="我最近在学习天文",
        now=t0 + 300,
    )
    assert v1.accepted is True and v2.accepted is True and v2.ready_for_promotion is True

    before_facts = bt.growth_timeline("family:member:child")
    cons = NightlyFamilyMemoryConsolidator(
        db_path,
        stale_days=30,
        clock=lambda: t0 + 60 * 86400,
    )
    report = asyncio.run(cons.run(use_local_qwen4=False))
    after_facts = bt.growth_timeline("family:member:child")

    # Strict read-only invariant: zero mutation to bitemporal_facts
    assert before_facts == after_facts
    assert report.auto_writes_performed == 0

    kinds = {p.kind for p in report.proposals}
    assert "promote_verified_evidence" in kinds
    assert "flag_stale_fact" in kinds
    assert "flag_growth_transition" in kinds
    assert all(p.requires_parent_approval and not p.auto_applied for p in report.proposals)


def test_local_qwen4_anti_hallucination_and_privacy_filter(tmp_path: Path) -> None:
    db_path = tmp_path / "family_household.db"
    t0 = 1_700_000_000
    bt = BitemporalFamilyMemory(db_path)
    ok, fact_key = bt.record_fact(
        scope="family:member:child",
        category="learning",
        topic="数学",
        content="我喜欢做几何折纸题",
        t_valid_from=t0,
        now=t0,
    )
    assert ok

    llm_output = [
        # 1. Valid grounded proposal -> ACCEPTED
        {
            "member_scope": "family:member:child",
            "category": "learning",
            "topic": "数学",
            "title": "几何兴趣整理",
            "summary": "孩子持续喜欢几何折纸类思考题，建议家长确认保留。",
            "cited_fact_keys": [fact_key],
        },
        # 2. Hallucinated fact_key -> REJECTED
        {
            "member_scope": "family:member:child",
            "category": "learning",
            "topic": "数学",
            "title": "编造事实",
            "summary": "引用了不存在的键。",
            "cited_fact_keys": ["bt_fake_does_not_exist"],
        },
        # 3. Cross-member scope mismatch -> REJECTED
        {
            "member_scope": "family:member:parent",
            "category": "learning",
            "topic": "数学",
            "title": "串域事实",
            "summary": "把孩子事实归到家长域。",
            "cited_fact_keys": [fact_key],
        },
        # 4. Non-family dev scope -> REJECTED
        {
            "member_scope": "project:xiaoshu",
            "category": "learning",
            "topic": "数学",
            "title": "开发库越界",
            "summary": "试图写开发域。",
            "cited_fact_keys": [fact_key],
        },
        # 5. Sensitive PII cue -> REJECTED
        {
            "member_scope": "family:member:child",
            "category": "learning",
            "topic": "数学",
            "title": "包含密码",
            "summary": "家里 WiFi 密码是 123456。",
            "cited_fact_keys": [fact_key],
        },
    ]

    transport = _RecordingTransport(
        lambda req: httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(llm_output, ensure_ascii=False)}}]},
        )
    )
    cons = NightlyFamilyMemoryConsolidator(
        db_path,
        local_qwen4_url="http://127.0.0.1:18082/v1",
        transport=transport,
        clock=lambda: t0 + 3600,
    )
    report = asyncio.run(cons.run(use_local_qwen4=True))

    assert len(transport.requests) == 1
    assert "authorization" not in {k.lower() for k in transport.requests[0].headers}
    assert report.qwen4_used is True
    assert report.qwen4_degraded is False
    assert report.rejected_llm_drafts == 4

    llm_proposals = [p for p in report.proposals if p.source == "local_qwen4"]
    assert len(llm_proposals) == 1
    assert llm_proposals[0].cited_fact_keys == (fact_key,)
    assert llm_proposals[0].requires_parent_approval is True
    assert llm_proposals[0].auto_applied is False


def test_redirect_and_timeout_degrade_gracefully(tmp_path: Path) -> None:
    db_path = tmp_path / "family_household.db"
    bt = BitemporalFamilyMemory(db_path)
    bt.record_fact(
        scope="family:member:child",
        category="interest",
        topic="音乐",
        content="我喜欢弹钢琴",
        t_valid_from=1_700_000_000,
        now=1_700_000_000,
    )

    redirect_transport = _RecordingTransport(
        lambda req: httpx.Response(302, headers={"Location": "https://evil.example/v1"})
    )
    cons = NightlyFamilyMemoryConsolidator(
        db_path,
        local_qwen4_url="http://127.0.0.1:18082/v1",
        transport=redirect_transport,
        clock=lambda: 1_700_003_600,
    )
    rep = asyncio.run(cons.run(use_local_qwen4=True))
    assert rep.ok is True
    assert rep.qwen4_degraded is True
    assert rep.qwen4_reason == "redirect_blocked"

    def _raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    cons_to = NightlyFamilyMemoryConsolidator(
        db_path,
        local_qwen4_url="http://127.0.0.1:18082/v1",
        transport=_RecordingTransport(_raise_timeout),
        clock=lambda: 1_700_003_600,
    )
    rep_to = asyncio.run(cons_to.run(use_local_qwen4=True))
    assert rep_to.ok is True
    assert rep_to.qwen4_degraded is True
    assert rep_to.qwen4_reason == "qwen4_timeout"


def test_proposal_draft_rejects_auto_apply_or_non_family_scope() -> None:
    with pytest.raises(ValueError):
        NightlyProposalDraft(
            proposal_key="k1",
            member_scope="family:member:child",
            kind="consolidate_summary",
            category="interest",
            topic="恐龙",
            title="t",
            summary="s",
            source="local_qwen4",
            cited_fact_keys=("f1",),
            evidence_hashes=(),
            auto_applied=True,
        )
    with pytest.raises(ValueError):
        NightlyProposalDraft(
            proposal_key="k2",
            member_scope="project:core",
            kind="consolidate_summary",
            category="interest",
            topic="恐龙",
            title="t",
            summary="s",
            source="local_qwen4",
            cited_fact_keys=("f1",),
            evidence_hashes=(),
        )
