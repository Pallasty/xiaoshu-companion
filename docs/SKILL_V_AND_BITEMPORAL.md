# Skill-V 可证伪技能契约与双时效家庭记忆原型（W3）

本文档记录 Wave 1 工作流 **W3**（`feat/w3-skillv-memory`）交付的两个纯隔离模块，以及 Wave 2（`W-INT`）的最小接线方案。

## 1. 模块清单与职责

1. **`server/skill_contracts.py`**（借鉴 Skill-V `arXiv:2610.11781`、SkillSmith `arXiv:2606.01314` 与 ReHarness）
   - `ApplicabilityRule`：确定性适用性过滤器（正/负正则、长度上限、公开模式约束），在调用技能前排除明显不适用输入。
   - `SkillContract` + `SkillContractStore`：版本化、带 `protected_invariants` 与 `supersedes` 谱系的技能契约；原子只插入（`ON CONFLICT(key) DO NOTHING`），撤销后永不复活。
   - `revise_contract(...)`：结果驱动的非回归修订器——必须保留全部受保护不变量、通过 `RubricRegistry` 确定性校验、在历史 `ReplayCase` 上**零回归**且**至少修复 1 条失败**，才原子写入新版本并将旧版本标为 `superseded`。
   - `AntiPatternRegistry`：记录失败签名、错误哈希与禁用子串，在发布和修订前自动否决重复已知错误的提案。
   - `default_rubric_registry()`：已预置 `catalog:terms`、`catalog:mic`、`catalog:list` 三个校验器，直接复接现有 `skill_catalog.validated`。

2. **`server/bitemporal_memory.py`**（借鉴 Graphiti 双时效边与 Hindsight 证据支撑观察）
   - `BitemporalFamilyMemory`：严格校验 `is_valid_family_scope(scope)`；偏好变更或撤回时仅关闭有效窗口（`t_valid_until` / `t_invalidated_at` / `status`）并写入 `supersedes_key`，**绝不物理删除成长历史**；提供 `query_current`、`query_as_of` 与 `growth_timeline`。
   - `EvidenceAccumulator`：按 `(member_scope, category, topic)` 累计去重后的第一人称原文引证哈希；过滤否定、第三方、假设、隐私词与非封闭主题；`stable` 模式需达到 `min_distinct_evidence` 才触发提升，`explicit`（儿童默认）仍强制显式“记住”请求，`history_only`/访客一律拒绝。

## 2. Wave 2（`W-INT`）建议接线点

- **技能层**：在 `server/skill_catalog.py` 的 `SkillCoach.answer` 前置调用 `SkillContractStore.filter_applicable`，并在教学失败时写入 `AntiPatternRegistry`；后续扩展新技能边界时通过 `revise_contract` 配合冻结的 `ReplayCase` 做非回归门禁。
- **记忆层**：在 `server/personal.py` 与 `server/learning.py` 之间接入 `EvidenceAccumulator`，对自然重复出现的第一人称偏好生成“证据已达标”的候选提议；家庭库写入与撤回同步维护 `BitemporalFamilyMemory` 双时效视图，家长面板可展示孩子跨时间的 `growth_timeline`。
