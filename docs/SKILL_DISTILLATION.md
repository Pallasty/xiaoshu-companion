# D-Skill / SKILL-KD 离线师生蒸馏管线（Wave 3 #7）

状态：**Module-First 隔离模块与单测已就绪（未修改现网 `server/app.py` / `server/router.py` 主路由）**。

## 1. 目标与边界

将云端教师模型在公开、有界任务上产出的数据载荷，经确定性校验、反模式否决、正反对比回放与零回归门禁后，沉淀为本地 `SkillContractStore` 中的版本化技能契约；后续由 `LocalSkillStudent` 在本机亚毫秒级零外发执行。

## 2. 不可妥协护栏

1. **隐私隔离红线**：`DistillationSpec.validate_public()` 与 `check_public_spec()` 在调用教师前拦截 `family:member:*` / `family:parent:*` 作用域、邮箱、手机号、身份证号、API 密钥、本机私有路径及超长文本，严禁家庭原文出网。
2. **意图非授权**：教师输出仅视为不可信 JSON 数据载荷，绝不 `eval`/`exec`，必须通过 `RubricRegistry.validate(...)`。
3. **正反对比门禁（Contrastive Gate）**：每个蒸馏任务必须同时提供正例（`role="positive"`，命中且输出匹配）与反例（`role="negative"`，边界陷阱/无关输入必须拒绝），全部通过才允许发布。
4. **自动反模式沉淀**：未通过 Rubric 校验、对比门禁或触发历史回归的载荷，自动按 SHA-256 写入 `AntiPatternRegistry`，同错再次出现时直接否决。
5. **非回归修订**：更新已有技能（`vN -> v(N+1)`）强制走 `SkillContractStore.revise_contract(...)`，必须保留全部 `protected_invariants`、历史用例零回归且至少严格修复 1 条失败用例。
6. **诚实指标**：`DistillationStats.snapshot()` 只暴露原始分子/分母计数（`student_hits / student_queries`、`distill_published / distill_attempts`）与真实耗时。

## 3. 模块清单

| 文件 | 职责 |
|---|---|
| `server/skill_distill.py` | `DSkillDistiller`、`LocalSkillStudent`、`DistillationSpec`、`ContrastiveExample`、内置确定性 Rubric（`distill:affine_unit`、`distill:checklist` + 复用 `catalog:*`） |
| `tests/test_skill_distill.py` | 隐私边界拦截、正反对比门禁、亚毫秒本地执行、失败自动写反模式、零回归版本修订与 `catalog:terms` 端到端互操作单测 |

## 4. 后续集成闸门建议（Wire-Later）

- 离线批次脚本读取脱敏公开任务队列 → 调用 `DSkillDistiller.distill(...)` 写入独立技能契约库；
- 经家长审核或固定回放集验收后，在 `server/router.py` 快速层之前挂载 `LocalSkillStudent.answer(...)` 尝试本地毫秒级直答，未命中则无缝回落至现有本地 Qwen4 / 云端路由。
