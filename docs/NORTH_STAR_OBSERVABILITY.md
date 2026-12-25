# 北极星四项指标观测（Wave 4D / P2）

对应 `docs/VISION_AND_NORTH_STAR.md` 第 2 节，本模块（`server/north_star_metrics.py`）以**只读**方式直接聚合 `household.db` 中的真实自然家庭样本，严格公开原始分子与分母（样本为 0 时 `rate` 返回 `null`，绝不以合成题冒充自然收益）：

1. **`offline_verified_resolution`（本地零外发解决率）**：统计窗口内 `turns` 表中未走云端路由（非 `cloud`/`codex`/`freehand`/`cursor`/`kilo`/`grok`）的轮次占比。
2. **`anti_substitution`（儿童独立思考促进率）**：统计 `pedagogy_daily`（`audience='child'`）中 `autonomous_attempts / direct_answer_requests` 及零情感越界输出率。
3. **`no_restatement_continuity`（零重述跨端连续完成率）**：统计 `bitemporal_facts` 中合法 `family:*` 有效事实与历史演化脉络、跨设备活跃成员数，以及 `invalid_scope_leaks`（必须为 `0`）。
4. **`turn_taking_quality`（自然交互延迟与误打断率）**：统计 `turns` 端到端/LLM 延迟 P50/P95、`routing_logs` 中断率及 `turn_calibration` 校准快照。

## 家长只读接口
- `GET /api/parent/north_star?days=30`（需 `X-Advanced-Token` 家长鉴权）
- `GET /api/parent/status` 同步内嵌 `north_star` 字段
