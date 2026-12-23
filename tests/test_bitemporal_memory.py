"""Isolated tests for bi-temporal family memory and Hindsight evidence accumulation."""

from __future__ import annotations

from pathlib import Path

from server.bitemporal_memory import BitemporalFamilyMemory, EvidenceAccumulator


def test_bitemporal_invalidation_preserves_growth_history(tmp_path: Path) -> None:
    mem = BitemporalFamilyMemory(tmp_path / "bt.db")
    scope = "family:member:kid1"

    # Non-family scopes are strictly rejected
    ok, reason = mem.record_fact(scope="project:/Data/CascadeProjects", category="interest", topic="恐龙", content="我喜欢恐龙")
    assert not ok and reason == "invalid_family_scope"

    # Age 8: likes dinosaurs
    ok, k1 = mem.record_fact(scope=scope, category="interest", topic="恐龙", content="我喜欢恐龙", t_valid_from=100, now=100)
    assert ok
    # Duplicate active fact rejected
    dup_ok, dup_reason = mem.record_fact(scope=scope, category="interest", topic="恐龙", content="我喜欢恐龙", t_valid_from=120, now=120)
    assert not dup_ok and dup_reason == "duplicate_active_fact"

    # Age 10: withdraws dinosaurs, starts astronomy
    assert mem.withdraw_fact(scope=scope, category="interest", topic="恐龙", now=200)
    ok, k2 = mem.record_fact(scope=scope, category="interest", topic="天文", content="我喜欢天文", t_valid_from=300, now=300)
    assert ok

    # Current query returns ONLY astronomy (no stale dinosaur)
    current = mem.query_current(scope)
    assert [f.topic for f in current] == ["天文"]

    # Point-in-time query at t=150 still remembers dinosaur without polluting current
    past = mem.query_as_of(scope, 150)
    assert [f.topic for f in past] == ["恐龙"]

    # Growth timeline preserves full history
    timeline = mem.growth_timeline(scope)
    assert [(f.topic, f.status) for f in timeline] == [("恐龙", "withdrawn"), ("天文", "active")]
    assert timeline[0].fact_key == k1 and timeline[1].fact_key == k2


def test_bitemporal_speech_pace_supersedes_prior_edge(tmp_path: Path) -> None:
    mem = BitemporalFamilyMemory(tmp_path / "bt.db")
    scope = "family:member:parent1"

    ok1, k1 = mem.record_fact(scope=scope, category="speech", topic="说慢一点", content="我希望你以后说慢一点", t_valid_from=100, now=100)
    ok2, k2 = mem.record_fact(scope=scope, category="speech", topic="说快一点", content="我希望你以后说快一点", t_valid_from=500, now=500)
    assert ok1 and ok2

    current = mem.query_current(scope, category="speech")
    assert len(current) == 1 and current[0].fact_key == k2 and current[0].supersedes_key == k1
    assert [f.topic for f in mem.query_as_of(scope, 250, category="speech")] == ["说慢一点"]


def test_evidence_accumulator_proof_count_and_counterexamples(tmp_path: Path) -> None:
    acc = EvidenceAccumulator(tmp_path / "ev.db", min_distinct_evidence=2)
    scope = "family:member:parent1"

    # Single natural observation in stable mode is not yet ready for promotion
    v1 = acc.observe(scope=scope, role="parent", mode="stable", category="interest", utterance="我特别喜欢天文", now=100)
    assert v1.accepted and not v1.ready_for_promotion and v1.distinct_count == 1

    # Repeating the exact same utterance does not inflate proof count
    v1_dup = acc.observe(scope=scope, role="parent", mode="stable", category="interest", utterance="我特别喜欢天文", now=110)
    assert v1_dup.accepted and not v1_dup.ready_for_promotion and v1_dup.distinct_count == 1

    # Second distinct verbatim observation meets threshold
    v2 = acc.observe(scope=scope, role="parent", mode="stable", category="interest", utterance="我平时最爱看天文", now=200)
    assert v2.accepted and v2.ready_for_promotion and v2.distinct_count == 2
    assert v2.canonical_fact == "我喜欢天文" and len(v2.evidence_hashes) == 2

    # Child default explicit mode requires explicit "记住" request
    child_scope = "family:member:kid1"
    c_implicit = acc.observe(scope=child_scope, role="child", mode=None, category="interest", utterance="我喜欢恐龙", now=300)
    assert not c_implicit.accepted and c_implicit.reason == "explicit_request_required"
    c_explicit = acc.observe(scope=child_scope, role="child", mode=None, category="interest", utterance="请记住我喜欢恐龙", now=310)
    assert c_explicit.accepted and c_explicit.ready_for_promotion and c_explicit.canonical_fact == "我喜欢恐龙"

    # Counterexamples: guest, negation, third-party, hypothetical, PII
    for bad_text, expected_reason in (
        ("我不喜欢恐龙", "disallowed_cue"),
        ("我同学喜欢恐龙", "disallowed_cue"),
        ("我如果喜欢恐龙", "disallowed_cue"),
        ("我的地址在恐龙路", "disallowed_cue"),
        ("同学喜欢恐龙", "not_first_person"),
        ("如果我喜欢恐龙", "not_first_person"),
    ):
        res = acc.observe(scope=scope, role="parent", mode="stable", category="interest", utterance=bad_text, now=400)
        assert not res.accepted and res.reason == expected_reason
    guest = acc.observe(scope=scope, role="guest", mode="stable", category="interest", utterance="我喜欢恐龙", now=400)
    assert not guest.accepted and guest.reason == "history_only_policy"
