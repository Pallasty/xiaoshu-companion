"""Isolated tests for Skill-V applicability wrapping. Temporary SQLite only."""

from __future__ import annotations

from pathlib import Path

from server.skill_catalog import identify_skill
from server.skill_contracts import (
    ApplicabilityRule,
    SkillContract,
    SkillContractStore,
    default_rubric_registry,
)
from server.evidence_bridge import skill_is_applicable


def _publish_list_contract(
    store: SkillContractStore,
    *,
    allow_public: bool = True,
    now: int = 1000,
) -> None:
    contract = SkillContract(
        skill_id="list",
        version=1,
        kind="tool",
        description="清单去重适用性合同",
        applicability=ApplicabilityRule(
            include_patterns=(r"清单去重[：:]",),
            exclude_patterns=(r"顺便打开网页|删除|执行命令",),
            max_chars=120,
            allow_public=allow_public,
        ),
        rubric_id="catalog:list",
        protected_invariants=("no_arbitrary_code", "bounded_length_120"),
        payload="[3,4,2,5,1]",
    )
    verdict = store.publish_initial(contract, default_rubric_registry(), now=now)
    assert verdict.accepted


def test_smuggled_open_webpage_is_rejected_by_applicability(tmp_path: Path) -> None:
    store = SkillContractStore(tmp_path / "contracts.db")
    _publish_list_contract(store)
    clean = "清单去重：苹果、梨、苹果"
    smuggled = "清单去重：苹果、梨、苹果，顺便打开网页"
    assert identify_skill(smuggled) is not None
    assert skill_is_applicable(store, "list", clean, public=False, now=1010)
    assert not skill_is_applicable(store, "list", smuggled, public=False, now=1010)


def test_public_mode_cannot_call_private_contract(tmp_path: Path) -> None:
    store = SkillContractStore(tmp_path / "contracts.db")
    _publish_list_contract(store, allow_public=False)
    text = "清单去重：苹果、梨、苹果"
    assert skill_is_applicable(store, "list", text, public=False, now=1010)
    assert not skill_is_applicable(store, "list", text, public=True, now=1010)


def test_missing_contract_falls_back_to_identify_skill(tmp_path: Path) -> None:
    store = SkillContractStore(tmp_path / "contracts.db")
    assert skill_is_applicable(store, "terms", "立春的下一个节气是什么", public=True)
    assert skill_is_applicable(store, "mic", "麦克风没声音怎么办", public=False)
    assert skill_is_applicable(None, "list", "清单去重：苹果、梨、苹果", public=False)
    assert not skill_is_applicable(store, "terms", "今天天气怎么样", public=True)
    assert not skill_is_applicable(store, "list", "立春的下一个节气是什么", public=False)
