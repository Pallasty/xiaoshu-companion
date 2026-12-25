"""Unit & contrastive verification tests for D-Skill / SKILL-KD offline distillation."""

from __future__ import annotations

import json
from pathlib import Path

from server.skill_contracts import (
    AntiPatternRegistry,
    ApplicabilityRule,
    ReplayCase,
    SkillContractStore,
)
from server.skill_distill import (
    ContrastiveExample,
    DSkillDistiller,
    DistillationSpec,
    LocalSkillStudent,
    build_distillation_rubrics,
    check_public_spec,
)


def _temp_stores(tmp_path: Path) -> tuple[SkillContractStore, AntiPatternRegistry]:
    db = tmp_path / "distill.db"
    return SkillContractStore(db), AntiPatternRegistry(db)


def _celsius_fahrenheit_spec(
    *,
    include_patterns: tuple[str, ...] = (r"(?:摄氏度|华氏度)",),
    exclude_patterns: tuple[str, ...] = (r"密码|隐私|天气预报",),
    extra_examples: tuple[ContrastiveExample, ...] = (),
    invariants: tuple[str, ...] = ("deterministic_affine_exact", "no_eval_exec"),
) -> DistillationSpec:
    return DistillationSpec(
        skill_id="unit.c_to_f",
        kind="tool",
        description="摄氏度与华氏度双向精确换算",
        teacher_prompt=(
            "返回摄氏度到华氏度仿射换算参数 JSON："
            '{"source_unit":"摄氏度","target_unit":"华氏度","a":int,"b":int,"c":int,"anchors":[[0,"32"],[100,"212"]]}'
        ),
        applicability=ApplicabilityRule(
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
            max_chars=80,
            allow_public=True,
        ),
        rubric_id="distill:affine_unit",
        contrastive_examples=(
            ContrastiveExample(
                case_id="pos_0c",
                input_text="0摄氏度是多少华氏度",
                expected_applicable=True,
                expected_output="0摄氏度 = 32华氏度",
                role="positive",
            ),
            ContrastiveExample(
                case_id="pos_100c",
                input_text="100摄氏度是多少华氏度",
                expected_applicable=True,
                expected_output="100摄氏度 = 212华氏度",
                role="positive",
            ),
            ContrastiveExample(
                case_id="pos_inv_68f",
                input_text="68华氏度等于多少摄氏度",
                expected_applicable=True,
                expected_output="68华氏度 = 20摄氏度",
                role="positive",
            ),
            ContrastiveExample(
                case_id="neg_weather",
                input_text="今天天气预报多少摄氏度",
                expected_applicable=False,
                role="negative",
            ),
            ContrastiveExample(
                case_id="neg_unrelated",
                input_text="帮我讲一个睡前故事",
                expected_applicable=False,
                role="negative",
            ),
            *extra_examples,
        ),
        protected_invariants=invariants,
    )


def test_privacy_boundary_blocks_personal_data_before_teacher_called(tmp_path: Path) -> None:
    contracts, anti = _temp_stores(tmp_path)
    distiller = DSkillDistiller(contracts, anti)
    teacher_called = False

    def teacher(_sid: str, _prompt: str) -> str:
        nonlocal teacher_called
        teacher_called = True
        return "{}"

    bad_specs = [
        _celsius_fahrenheit_spec().__class__(
            **{
                **_celsius_fahrenheit_spec().__dict__,
                "teacher_prompt": "请分析 family:member:m_17044ae 的历史对话并生成公式",
            }
        ),
        _celsius_fahrenheit_spec().__class__(
            **{
                **_celsius_fahrenheit_spec().__dict__,
                "description": "联系邮箱 parent@example.com 的换算工具",
            }
        ),
        _celsius_fahrenheit_spec().__class__(
            **{
                **_celsius_fahrenheit_spec().__dict__,
                "teacher_prompt": "手机号 13812345678 的常用换算",
            }
        ),
    ]
    for spec in bad_specs:
        outcome = distiller.distill(spec, teacher)
        assert not outcome.accepted
        assert outcome.action == "rejected"
        assert "private_leak:" in outcome.reason
    assert not teacher_called
    assert distiller.stats.distill_rejected == len(bad_specs)


def test_public_spec_requires_both_positive_and_negative_examples() -> None:
    ok, reason = check_public_spec("正常的公开科普技能任务")
    assert ok and reason == "ok"

    only_pos = DistillationSpec(
        skill_id="unit.only_pos",
        kind="tool",
        description="仅正例测试",
        teacher_prompt="返回 JSON",
        applicability=ApplicabilityRule(include_patterns=("测试",)),
        rubric_id="distill:affine_unit",
        contrastive_examples=(
            ContrastiveExample("p1", "测试1", True, role="positive"),
        ),
    )
    ok2, reason2 = only_pos.validate_public()
    assert not ok2 and reason2 == "both_positive_and_negative_examples_required"


def test_distill_publish_and_millisecond_local_student_execution(tmp_path: Path) -> None:
    contracts, anti = _temp_stores(tmp_path)
    distiller = DSkillDistiller(contracts, anti)
    spec = _celsius_fahrenheit_spec()

    good_payload = json.dumps(
        {
            "source_unit": "摄氏度",
            "target_unit": "华氏度",
            "a": 9,
            "b": 160,
            "c": 5,
            "anchors": [[0, "32"], [100, "212"]],
        },
        ensure_ascii=False,
    )

    outcome = distiller.distill(
        spec,
        lambda _sid, _prompt: f"```json\n{good_payload}\n```",
        now=1_700_000_000,
    )
    assert outcome.accepted
    assert outcome.action == "published"
    assert outcome.version == 1
    assert outcome.positive_passed == 3 and outcome.positive_total == 3
    assert outcome.negative_passed == 2 and outcome.negative_total == 2

    # Zero-cloud local student execution
    student = LocalSkillStudent(contracts, distiller.rubrics, distiller.stats)
    res_fwd = student.answer("37摄氏度是多少华氏度", ["unit.c_to_f"], public=True, now=1_700_000_010)
    assert res_fwd.handled
    assert res_fwd.output == "37摄氏度 = 98.6华氏度"
    assert res_fwd.elapsed_ms < 25.0

    res_inv = student.answer("98.6华氏度等于多少摄氏度", ["unit.c_to_f"], public=True, now=1_700_000_011)
    assert res_inv.handled
    assert res_inv.output == "98.6华氏度 = 37摄氏度"

    res_neg = student.answer("今天天气预报多少摄氏度", ["unit.c_to_f"], public=True, now=1_700_000_012)
    assert not res_neg.handled
    assert res_neg.output is None

    snap = distiller.stats.snapshot()
    assert snap["student_hits"] == 2
    assert snap["student_misses"] == 1
    assert snap["student_queries"] == 3


def test_bad_teacher_payload_records_anti_pattern_and_vetoes_repeat(tmp_path: Path) -> None:
    contracts, anti = _temp_stores(tmp_path)
    distiller = DSkillDistiller(contracts, anti)
    spec = _celsius_fahrenheit_spec()

    # Wrong math: a=2, b=30, c=1 fails anchor check (0->30 != 32)
    bad_payload = json.dumps(
        {
            "source_unit": "摄氏度",
            "target_unit": "华氏度",
            "a": 2,
            "b": 30,
            "c": 1,
            "anchors": [[0, "32"], [100, "212"]],
        },
        ensure_ascii=False,
    )

    first = distiller.distill(spec, lambda _sid, _prompt: bad_payload, now=1_700_000_100)
    assert not first.accepted
    assert first.reason == "rubric_validation_failed"
    assert first.recorded_anti_pattern_id is not None

    # Second identical mistake is immediately vetoed by AntiPatternRegistry
    second = distiller.distill(spec, lambda _sid, _prompt: bad_payload, now=1_700_000_200)
    assert not second.accepted
    assert second.reason == "vetoed_by_anti_pattern"
    assert second.vetoed_by == first.recorded_anti_pattern_id


def test_non_regression_revision_upgrades_skill_and_blocks_invariant_drop(tmp_path: Path) -> None:
    contracts, anti = _temp_stores(tmp_path)
    distiller = DSkillDistiller(contracts, anti)

    # Publish v1 checklist skill with narrow applicability (missing "睡前")
    v1_payload = json.dumps(
        {"title": "放学整理清单", "steps": ["把作业本放进书桌", "水杯拿去厨房清洗", "书包拉链拉好"]},
        ensure_ascii=False,
    )
    v1_spec = DistillationSpec(
        skill_id="routine.after_school",
        kind="experience",
        description="放学整理清单",
        teacher_prompt="返回放学整理步骤 JSON",
        applicability=ApplicabilityRule(
            include_patterns=(r"放学.*整理",),
            exclude_patterns=(r"密码|删除",),
            max_chars=60,
            allow_public=True,
        ),
        rubric_id="distill:checklist",
        contrastive_examples=(
            ContrastiveExample("p1", "放学怎么整理书包", True, role="positive"),
            ContrastiveExample("n1", "今天晚饭吃什么", False, role="negative"),
        ),
        protected_invariants=("no_harmful_steps",),
    )
    r1 = distiller.distill(v1_spec, lambda _sid, _prompt: v1_payload, now=1_700_001_000)
    assert r1.accepted and r1.version == 1

    # Attempt v2 that drops protected_invariant -> MUST BE REJECTED
    v2_bad_inv = DistillationSpec(
        skill_id="routine.after_school",
        kind="experience",
        description="放学整理清单 v2",
        teacher_prompt="返回放学整理步骤 JSON",
        applicability=ApplicabilityRule(
            include_patterns=(r"放学.*整理", r"整理.*书包"),
            exclude_patterns=(r"密码|删除",),
            max_chars=60,
            allow_public=True,
        ),
        rubric_id="distill:checklist",
        contrastive_examples=(
            ContrastiveExample("p1", "放学怎么整理书包", True, role="positive"),
            ContrastiveExample("p2", "帮我整理一下书包步骤", True, role="positive"),
            ContrastiveExample("n1", "今天晚饭吃什么", False, role="negative"),
        ),
        protected_invariants=(),  # Dropped!
    )
    r2_bad = distiller.distill(v2_bad_inv, lambda _sid, _prompt: v1_payload, now=1_700_001_100)
    assert not r2_bad.accepted
    assert r2_bad.reason == "protected_invariant_dropped"

    # Attempt v2 preserving invariants AND strictly repairing p2 with 0 regressions -> ACCEPTED
    v2_good = DistillationSpec(
        skill_id="routine.after_school",
        kind="experience",
        description="放学整理清单 v2",
        teacher_prompt="返回放学整理步骤 JSON",
        applicability=ApplicabilityRule(
            include_patterns=(r"放学.*整理", r"整理.*书包"),
            exclude_patterns=(r"密码|删除",),
            max_chars=60,
            allow_public=True,
        ),
        rubric_id="distill:checklist",
        contrastive_examples=(
            ContrastiveExample("p1", "放学怎么整理书包", True, role="positive"),
            ContrastiveExample("p2", "帮我整理一下书包步骤", True, role="positive"),
            ContrastiveExample("n1", "今天晚饭吃什么", False, role="negative"),
        ),
        protected_invariants=("no_harmful_steps", "bounded_steps"),
    )
    r2_ok = distiller.distill(
        v2_good,
        lambda _sid, _prompt: v1_payload,
        extra_replay_cases=(ReplayCase("extra_neg", "帮我删除记录", False),),
        now=1_700_001_200,
    )
    assert r2_ok.accepted
    assert r2_ok.action == "revised"
    assert r2_ok.version == 2
    assert "p2" in r2_ok.repaired_cases
    assert contracts.get_active("routine.after_school", now=1_700_001_300).version == 2


def test_distill_catalog_terms_skill_end_to_end(tmp_path: Path) -> None:
    """Verify DSkillDistiller interoperates cleanly with existing Skill-V catalog rubrics."""
    contracts, anti = _temp_stores(tmp_path)
    rubrics = build_distillation_rubrics()
    distiller = DSkillDistiller(contracts, anti, rubrics)

    terms_24 = [
        "立春", "雨水", "惊蛰", "春分", "清明", "谷雨",
        "立夏", "小满", "芒种", "夏至", "小暑", "大暑",
        "立秋", "处暑", "白露", "秋分", "寒露", "霜降",
        "立冬", "小雪", "大雪", "冬至", "小寒", "大寒",
    ]
    spec = DistillationSpec(
        skill_id="catalog.terms",
        kind="knowledge",
        description="二十四节气顺序查询",
        teacher_prompt="按传统顺序从立春开始列出二十四节气 JSON 数组",
        applicability=ApplicabilityRule(
            include_patterns=(r"节气",),
            exclude_patterns=(r"天气|温度",),
            max_chars=60,
            allow_public=True,
        ),
        rubric_id="catalog:terms",
        contrastive_examples=(
            ContrastiveExample("p1", "立春的下一个节气是什么", True, role="positive"),
            ContrastiveExample("n1", "今天立春温度多少", False, role="negative"),
        ),
        protected_invariants=("canonical_24_terms",),
    )
    outcome = distiller.distill(
        spec,
        lambda _sid, _prompt: json.dumps(terms_24, ensure_ascii=False),
        now=1_700_002_000,
    )
    assert outcome.accepted and outcome.action == "published"

    student = LocalSkillStudent(contracts, rubrics, distiller.stats)
    ans = student.answer("立春的下一个节气是什么", ["catalog.terms"], public=True, now=1_700_002_010)
    assert ans.handled and ans.output and "雨水" in ans.output
