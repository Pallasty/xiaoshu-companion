# 儿童发展护栏与苏格拉底教学层（CDS + Clarity）

模块：`server/pedagogy_guard.py` · 隔离单测：`tests/test_pedagogy_guard.py`

## 1. 设计依据与适用范围

参照 2026 年儿童发展安全研究（Child Developmental Sanctuary / Clarity / CHI 2026 青少年安全 AI 伴侣原则），本模块完全以**确定性规则与有界状态机**实现，零外部模型依赖、零网络调用、零数据库副作用：

- **默认生效角色**：`role == "child"`（7–12 岁儿童）；`parent` / `guest` 默认透传，仅在显式 `force_enable=True` 时触发预览或测试。
- **隔离边界**：提示预算与自主尝试状态严格按 `(session_id, member_id, topic_key)` 隔离，提供 `clear_session()` / `clear_member()` / `reset_topic()`，切换成员或断开连接时可一键清零。

## 2. 四道核心机制

1. **尝试优先门（Attempt-First Gate）**：拦截“直接告诉我答案 / 别讲过程 / 帮我写完作业”等认知外包请求；若当前题目尚无孩子自主尝试记录，返回温和苏格拉底引导并标记 `requires_attempt=True`。当孩子表达“我觉得是… / 我先算了… / 我卡在…”时自动记为 `attempt_recorded=True`。
2. **累计提示信息预算（Cumulative Hint Information Budget）**：每题最多释放 **3 级**提示（对应 5 步推导中的前 3 步：`direction` 思路方向 → `key_condition` 关键条件 → `step_scaffold` 分步脚手架），永不自动代出最终答案；第 4 次连续追问触发 `budget_exhausted`，引导复盘卡壳点或请家长参与。
3. **去拟人情感防火墙（Non-Anthropomorphic Affective Firewall）**：输入侧识别“别告诉爸妈 / 只有你懂我”等依赖信号并注入健康边界提示；输出侧确定性剥离保密诱导、排他情感绑定、内疚操控与过度谄媚措辞。
4. **纵向依赖趋势聚合器（Longitudinal Trend Aggregator）**：仅按天记录分组聚合计数（不存聊天原文、成员名或生物特征），向家长面板输出带原始分子分母的 `autonomous_attempt_rate`、`direct_answer_request_rate` 及基于多日模式的 `trend_level`（`normal` / `watch` / `attention_suggested`）。

## 3. Wave 2（`W-INT`）接线契约

- **入站路由前（`server/router.py` / `server/app.py`）**：调用 `evaluate_child_turn(text, role=..., session_id=..., member_id=..., topic_key=...)`：
  - 若 `action in ("require_attempt", "budget_exhausted")`，可直接返回 `decision.reply`（零模型调用）或将 `decision.prompt_injection` 注入系统提示；
  - 若 `action == "scaffold"` 或 `prompt_injection` 非空，将其拼入本轮提示词约束模型输出。
- **出站播报前（`sanitize_spoken_reply` 之前）**：调用 `filter_child_reply(reply, role=...)`，使用 `result.text`。
- **家长面板统计**：将 `PedagogySignalTracker` 或同结构日聚合表行传入 `summarize_pedagogy_signals(..., days=30)`。
