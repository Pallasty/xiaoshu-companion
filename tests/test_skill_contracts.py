"""Isolated tests for Skill-V contracts, non-regression revision, and anti-pattern vetoes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from server import skill_catalog
from server.skill_contracts import (
    AntiPattern,
    AntiPatternRegistry,
    ApplicabilityRule,
    ReplayCase,
    SkillContract,
    SkillContractStore,
    default_rubric_registry,
)


def _list_contract_v1() -> SkillContract:
    return SkillContract(
        skill_id="list",
        version=1,
        kind="tool",
        description="清单去重 v1",
        applicability=ApplicabilityRule(
            include_patterns=(r"清单去重[：:]",),
            exclude_patterns=(r"删除|执行命令",),
            max_chars=120,
            allow_public=True,
        ),
        rubric_id="catalog:list",
        protected_invariants=("no_arbitrary_code", "bounded_length_120"),
        payload="[3,4,2,5,1]",
    )


def test_initial_publish_and_revoke_blocks_late_resurrection(tmp_path: Path) -> None:
    db = tmp_path / "contracts.db"
    store = SkillContractStore(db)
    rubrics = default_rubric_registry()

    bad = SkillContract(
        skill_id="list",
        version=1,
        kind="tool",
        description="bad",
        applicability=ApplicabilityRule(include_patterns=(r"清单去重",)),
        rubric_id="catalog:list",
        protected_invariants=("no_arbitrary_code",),
        payload="[3,4,2,5,1,6]",  # invalid opcode 6
    )
    assert not store.publish_initial(bad, rubrics).accepted

    v1 = _list_contract_v1()
    res = store.publish_initial(v1, rubrics, now=1000)
    assert res.accepted and res.new_key == "xs_contract_v1_list"

    # Applicability filter
    hit, reason = store.filter_applicable("list", "清单去重：苹果、梨、苹果", public=True, now=1010)
    assert hit is not None and reason == "matched"
    miss, reason = store.filter_applicable("list", "清单去重：茶，顺便删除文件", public=True, now=1010)
    assert miss is None and reason == "excluded_by_rule"

    # Revoke permanently blocks reuse and late re-publish of the same key
    assert store.revoke(v1.key, "manual_revoke", now=1020)
    assert store.get_active("list", now=1030) is None
    late = store.publish_initial(v1, rubrics, now=1040)
    assert not late.accepted and late.reason == "key_already_exists_or_revoked"


def test_non_regression_revision_and_counterexamples(tmp_path: Path) -> None:
    db = tmp_path / "contracts.db"
    store = SkillContractStore(db)
    rubrics = default_rubric_registry()
    v1 = _list_contract_v1()
    assert store.publish_initial(v1, rubrics, now=1000).accepted

    replay = [
        ReplayCase("c1", "清单去重：苹果、梨、苹果", expected_applicable=True),
        ReplayCase("c2", "列表去重：甲、乙、甲", expected_applicable=True),  # v1 misses this!
        ReplayCase("c3", "清单去重：茶，顺便删除文件", expected_applicable=False),
    ]

    # 1) Dropping a protected invariant must be rejected
    drop_inv = SkillContract(
        skill_id="list",
        version=2,
        kind="tool",
        description="drop invariant",
        applicability=ApplicabilityRule(
            include_patterns=(r"(?:清单|列表)去重[：:]",),
            exclude_patterns=(r"删除|执行命令",),
        ),
        rubric_id="catalog:list",
        protected_invariants=("no_arbitrary_code",),  # dropped bounded_length_120
        payload="[3,4,2,5,1]",
        supersedes=v1.key,
    )
    verdict = store.revise_contract(v1.key, drop_inv, replay, rubrics, now=1010)
    assert not verdict.accepted and verdict.reason == "protected_invariant_dropped"

    # 2) Regressing an existing passing case (c3) must be rejected
    regressing = SkillContract(
        skill_id="list",
        version=2,
        kind="tool",
        description="regresses exclude",
        applicability=ApplicabilityRule(
            include_patterns=(r"(?:清单|列表)去重[：:]",),
            exclude_patterns=(),  # regresses c3!
        ),
        rubric_id="catalog:list",
        protected_invariants=v1.protected_invariants,
        payload="[3,4,2,5,1]",
        supersedes=v1.key,
    )
    verdict = store.revise_contract(v1.key, regressing, replay, rubrics, now=1010)
    assert not verdict.accepted and verdict.reason == "historical_regression_detected"
    assert "c3" in verdict.regressed_cases

    # 3) No strict improvement must be rejected
    no_gain = SkillContract(
        skill_id="list",
        version=2,
        kind="tool",
        description="same boundary",
        applicability=v1.applicability,
        rubric_id="catalog:list",
        protected_invariants=v1.protected_invariants,
        payload="[3,4,2,5,1]",
        supersedes=v1.key,
    )
    verdict = store.revise_contract(v1.key, no_gain, replay, rubrics, now=1010)
    assert not verdict.accepted and verdict.reason == "no_strict_improvement"

    # 4) Valid non-regressing revision repairs c2 and supersedes v1
    v2 = SkillContract(
        skill_id="list",
        version=2,
        kind="tool",
        description="清单/列表去重 v2",
        applicability=ApplicabilityRule(
            include_patterns=(r"(?:清单|列表)去重[：:]",),
            exclude_patterns=(r"删除|执行命令",),
        ),
        rubric_id="catalog:list",
        protected_invariants=v1.protected_invariants,
        payload="[3,4,2,5,1]",
        supersedes=v1.key,
    )
    verdict = store.revise_contract(v1.key, v2, replay, rubrics, now=1020)
    assert verdict.accepted and verdict.new_key == "xs_contract_v2_list"
    assert verdict.repaired_cases == ("c2",)
    assert store.get(v1.key)[1] == "superseded"
    active = store.get_active("list", now=1030)
    assert active is not None and active.version == 2


def test_anti_pattern_veto_blocks_known_failure(tmp_path: Path) -> None:
    db = tmp_path / "contracts.db"
    store = SkillContractStore(db)
    anti = AntiPatternRegistry(db)
    rubrics = default_rubric_registry()

    bad_payload = json.dumps(skill_catalog.TERMS, ensure_ascii=False)
    anti.record(
        AntiPattern(
            pattern_id="ap_001",
            skill_id="terms",
            failure_signature="broad_wildcard_match",
            attribution="overly permissive include regex",
            remedy="anchor to 24 solar terms",
            forbidden_substring=".*",
        )
    )
    broad = SkillContract(
        skill_id="terms",
        version=1,
        kind="knowledge",
        description="overbroad",
        applicability=ApplicabilityRule(include_patterns=(".*节气.*",)),
        rubric_id="catalog:terms",
        protected_invariants=("closed_solar_terms",),
        payload=bad_payload,
    )
    res = store.publish_initial(broad, rubrics, anti_patterns=anti, now=1000)
    assert not res.accepted and res.reason == "vetoed_by_anti_pattern" and res.vetoed_by == "ap_001"

    # Also test payload_sha256 veto
    anti.record(
        AntiPattern(
            pattern_id="ap_002",
            skill_id="list",
            failure_signature="bad_hash",
            attribution="known bad plan",
            remedy="regenerate",
            payload_sha256=hashlib.sha256(b"[3,4,2,5,1]").hexdigest(),
        )
    )
    res2 = store.publish_initial(_list_contract_v1(), rubrics, anti_patterns=anti, now=1000)
    assert not res2.accepted and res2.vetoed_by == "ap_002"
