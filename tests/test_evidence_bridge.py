"""Isolated tests for the Wave 3D evidence bridge. Temporary SQLite only."""

from __future__ import annotations

from pathlib import Path

from server.bitemporal_memory import BitemporalFamilyMemory, EvidenceAccumulator
from server.evidence_bridge import observe_preference_evidence
from server.memory_policy import durable_fact


def _acc(tmp_path: Path) -> EvidenceAccumulator:
    return EvidenceAccumulator(tmp_path / "evidence.db", min_distinct_evidence=2)


def test_child_single_natural_utterance_does_not_promote(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    decision = observe_preference_evidence(
        acc,
        scope="family:member:kid1",
        role="child",
        mode=None,
        category="interest",
        utterance="我喜欢恐龙",
        now=100,
    )
    assert not decision.promote
    assert not decision.writes_memory
    assert decision.reason == "explicit_request_required"
    assert "请明确说" in decision.proposal and "记住" in decision.proposal
    assert durable_fact("我喜欢恐龙", "child", None) == ""


def test_child_explicit_remember_still_does_not_auto_write(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    decision = observe_preference_evidence(
        acc,
        scope="family:member:kid1",
        role="child",
        mode=None,
        category="interest",
        utterance="请记住我喜欢恐龙",
        now=110,
    )
    assert decision.accepted
    assert decision.evidence is not None and decision.evidence.ready_for_promotion
    assert not decision.promote
    assert not decision.writes_memory
    assert decision.reason == "explicit_path_required"


def test_parent_needs_two_independent_quotes_before_candidate(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    scope = "family:member:parent1"
    first = observe_preference_evidence(
        acc,
        scope=scope,
        role="parent",
        mode="stable",
        category="interest",
        utterance="我特别喜欢天文",
        now=200,
    )
    assert first.accepted and not first.promote and first.distinct_count == 1
    assert first.proposal == ""

    second = observe_preference_evidence(
        acc,
        scope=scope,
        role="parent",
        mode="stable",
        category="interest",
        utterance="我平时最爱看天文",
        now=210,
    )
    assert second.accepted and second.promote and second.distinct_count == 2
    assert not second.writes_memory
    assert second.canonical_fact == "我喜欢天文"
    assert second.canonical_request == "记住我喜欢天文"
    assert durable_fact(second.canonical_fact, "parent", "stable") == "我喜欢天文"
    assert durable_fact(second.canonical_request, "parent", "stable") == "我喜欢天文"


def test_repeated_identical_quote_does_not_increase_distinct_count(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    scope = "family:member:parent1"
    first = observe_preference_evidence(
        acc,
        scope=scope,
        role="parent",
        mode="stable",
        category="interest",
        utterance="我特别喜欢天文",
        now=300,
    )
    repeat = observe_preference_evidence(
        acc,
        scope=scope,
        role="parent",
        mode="stable",
        category="interest",
        utterance="我特别喜欢天文",
        now=310,
    )
    assert first.distinct_count == 1
    assert repeat.accepted and not repeat.promote and repeat.distinct_count == 1


def test_history_only_guest_and_unsafe_cues_are_rejected(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    scope = "family:member:parent1"
    history = observe_preference_evidence(
        acc,
        scope=scope,
        role="parent",
        mode="history_only",
        category="interest",
        utterance="我喜欢恐龙",
        now=400,
    )
    assert not history.accepted and history.reason == "history_only_policy"
    assert not history.promote and history.proposal == ""

    guest = observe_preference_evidence(
        acc,
        scope=scope,
        role="guest",
        mode="stable",
        category="interest",
        utterance="我喜欢恐龙",
        now=401,
    )
    assert not guest.accepted and guest.reason == "history_only_policy"

    for utterance, reason in (
        ("我不喜欢恐龙", "disallowed_cue"),
        ("我同学喜欢恐龙", "disallowed_cue"),
        ("我如果喜欢恐龙", "disallowed_cue"),
        ("我的地址在恐龙路", "disallowed_cue"),
        ("同学喜欢恐龙", "not_first_person"),
        ("如果我喜欢恐龙", "not_first_person"),
    ):
        rejected = observe_preference_evidence(
            acc,
            scope=scope,
            role="parent",
            mode="stable",
            category="interest",
            utterance=utterance,
            now=410,
        )
        assert not rejected.accepted and rejected.reason == reason
        assert not rejected.promote and rejected.proposal == ""


def test_bridge_never_writes_bitemporal_family_facts(tmp_path: Path) -> None:
    acc = _acc(tmp_path)
    memory = BitemporalFamilyMemory(tmp_path / "bt.db")
    scope = "family:member:parent1"
    observe_preference_evidence(
        acc, scope=scope, role="parent", mode="stable", category="interest",
        utterance="我特别喜欢天文", now=500,
    )
    ready = observe_preference_evidence(
        acc, scope=scope, role="parent", mode="stable", category="interest",
        utterance="我平时最爱看天文", now=510,
    )
    assert ready.promote and not ready.writes_memory
    assert memory.query_current(scope) == []
