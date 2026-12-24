# 证据累计桥与 Skill-V 适用性过滤（Wave 3D）

模块：`server/evidence_bridge.py` · 隔离单测：`tests/test_evidence_bridge.py`、`tests/test_skill_applicability.py`

本模块是 Wave 1 `EvidenceAccumulator` / `SkillContractStore` 与现网 `nominate` / `suggest` / `SkillCoach.answer` 之间的**只提议、不落库**桥接层。`W3-INT` 已把它接到成员回合：儿童 `explicit` 仍要求明确“记住”；家长 `stable` 在两次独立证据后才把规范请求交给现有 `personal_answer`。技能调用前先走 `skill_is_applicable`。`learning.py` / `skill_catalog.py` 的对外函数签名保持不变。

## 1. 导出契约

```python
observe_preference_evidence(
    accumulator: EvidenceAccumulator,
    *,
    scope: str,
    role: str,
    mode: object,
    utterance: str,
    category: str | None = None,
    now: int | None = None,
) -> PreferenceEvidenceDecision

skill_is_applicable(
    store: SkillContractStore | None,
    skill_id: str,
    text: str,
    *,
    public: bool = False,
    now: int | None = None,
) -> bool
```

`PreferenceEvidenceDecision` 字段：`accepted`、`promote`、`writes_memory`（恒为 `False`）、`distinct_count`、`canonical_fact`、`canonical_request`、`proposal`、`reason`、`evidence`。

## 2. 记忆策略

- 包装 `EvidenceAccumulator.observe`，只累计去重后的第一人称原文哈希。
- 儿童默认 `explicit`：即使累计器报告证据达标，也只返回“请明确说记住…”提议，`promote=False`，绝不自动写入。
- 家长 `stable`：同一成员同一主题累计 ≥2 条去重第一人称原文后，才返回可提升候选；候选必须再过现有 `durable_fact`，只使用封闭主题规范句，不写模型自由文本。
- `history_only`、访客、否定、第三方、假设、隐私词一律拒绝。
- 桥接层不调用 `personal_answer` / `BitemporalFamilyMemory.record_fact`。

## 3. 技能适用性

- 有活跃合同时，以 `SkillContractStore.filter_applicable` 为准；夹带“顺便打开网页”等排除模式会被拒绝。
- 公开模式不可调用 `allow_public=False` 的合同。
- 无合同时回退现有 `identify_skill`，避免把已上线的节气 / 麦克风 / 清单三技能拦死。

## 4. 给 `W3-INT` 的接线建议

在 `server/app.py` 现有回合里、**调用 `nominate` / `suggest` 之前**：

1. 用 `RUNTIME.store.db_path` 初始化 `EvidenceAccumulator`（与已有 `SkillContractStore` 同库即可）。
2. 对成员自然偏好句调用 `observe_preference_evidence(...)`。
3. 若 `decision.proposal` 非空，按现有 `memory_confirm` 路径播报提议，不要写入。
4. 若 `decision.promote` 为真，只把 `decision.canonical_request` 交给现有 `durable_fact` + `personal_answer`；禁止把模型自由文本当偏好写入。
5. 儿童明确说“记住…”时，继续走现有 `nominate`，不要用本桥自动落库。

在 **`SkillCoach.answer` 之前**：

1. `req = identify_skill(text)`；若 `req` 为空则跳过技能。
2. 若 `not skill_is_applicable(RUNTIME.skill_contracts, req.skill, text, public=...)`，直接视为本轮不适用，不要进入教学或执行。
3. 无合同时该函数回退 `identify_skill`，现网三技能保持可达。
