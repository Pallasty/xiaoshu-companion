# Wave 4B：夜间本机 Qwen4 家庭记忆整理与 StreamDLM 沉默优先护栏

- **所属阶段**：小舒愿景升级 Wave 4 第二批 · `4B`（`feat/w4b-nightly-silence`）
- **愿景对齐**：补齐 `docs/VISION_AND_NORTH_STAR.md` P4 支柱中的「家庭区夜间本机 Qwen4 整理提案」与「StreamDLM 沉默优先主动性约束」。

---

## 1. StreamDLM 沉默优先主动性护栏（`server/proactive_silence.py`）

- **默认策略**：无人主动唤醒小舒时，默认输出永远为 `stay_silent`（该安静时隐身）。
- **六层确定性门禁**（任一未过即退回 `stay_silent`）：
  1. **禁止刷存在感**：`idle_chatter` 及所有未登记类别一律静默；
  2. **说话保护**：`user_speaking=True` 时绝不插话；
  3. **夜间静默时段**：默认 `21:30–07:30`（仅家长显式授权的 `emergency_alert` 可穿透）；
  4. **打断/忽略退避**：用户按停止/打断或忽略卡片后，进入 20 分钟退避期；
  5. **冷却与日预算**：同类最小间隔 30 分钟；默认每日非紧急主动卡片 `≤ 4` 次、主动语音 `≤ 2` 次（语音额度耗尽后优雅降级为 `silent_card_only`，次日自动重置）；
  6. **StreamDLM 净收益门禁**：要求 `utility_score ≥ 0.65` 且 `utility_score - interruption_cost ≥ 0.20`；并与 `server/duflex_policy.py` 协同，作业与游戏场景永不主动发声。

---

## 2. 夜间本机 Qwen4 家庭记忆整理与提案器（`server/nightly_consolidator.py`）

- **纯本机回环 Qwen4（零外发）**：
  - `validate_local_qwen4_url()` 仅允许 `http://127.0.0.1:<port>/v1`、`localhost` 或 `[::1]`（默认 `http://127.0.0.1:18082/v1`），强制 `trust_env=False`、`follow_redirects=False`，且不携带任何云端 API Key。
- **严格四域零串扰**：
  - 仅只读扫描家庭库中合法 `family:*` 域的 `bitemporal_facts` 与 `evidence_observations`，绝不触碰开发库 `project:*` 或核心 AB `state.db`。
- **只产提案、零自动覆盖**：
  - 确定性规则生成三类提案：`promote_verified_evidence`（累计 ≥2 条独立一致表达）、`flag_stale_fact`（超 `stale_days` 未更新）、`flag_growth_transition`（双时效边已迭代）。
  - 本机 Qwen4 归纳的 `consolidate_summary` 必须通过反幻觉与隐私门禁（引用的 `fact_key` 必须真实存在且属于同一 `family:*` 域，拒绝敏感隐私词），所有提案均固定 `requires_parent_approval=True, auto_applied=False`。
  - 本机 Qwen4 离线、超时或返回畸形 JSON 时自动降级（`qwen4_degraded=True`），仍完整输出确定性规则提案。

### 命令行干跑示例
```bash
# 纯确定性只读干跑（零写入、零外发）
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/run_nightly_consolidation.py --no-llm

# 使用本机回环 Qwen4 生成家长审核提案 JSON
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/run_nightly_consolidation.py \
  --json-out /tmp/nightly_proposals.json

# 生成并去重入家长待审批队列（仍然零自动写入长期记忆）
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/run_nightly_consolidation.py \
  --enqueue-pending --json-out /tmp/nightly_proposals.json
```

---

## 3. 家长审批闭环与夜间定时调度（Wave 4C）

1. **去重入待审批队列（零自动写库）**：
   - `enqueue_nightly_proposals` 仅将未重复的 `proposal_key` 草案写入 `HouseholdStore.proposals`（`status='pending'`），绝不自动写入 `bitemporal_facts` 或 Agent-Bridge 家庭记忆；
   - 家长面板提供「🌙 夜间记忆整理提案」按钮，触发 `POST /api/parent/memory/nightly_consolidate`（`enqueue_pending=true`）并刷新待审批列表；
   - 家长点击「批准」后：`promote_verified_evidence` / `consolidate_summary` / `flag_growth_transition` 正式写入 `BitemporalFamilyMemory.record_fact` 及 AB 家庭记忆；`flag_stale_fact` 调用 `BitemporalFamilyMemory.withdraw_fact` 关闭有效期并保留完整历史脉络。
2. **可选本机 systemd 定时任务模板**（默认不启用，按需手动安装）：
   ```bash
   mkdir -p ~/.config/systemd/user
   cp deploy/systemd/xiaoshu-nightly-consolidate.{service,timer} ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now xiaoshu-nightly-consolidate.timer
   ```
3. **StreamDLM 主动触达统一门控**：
   - 新增家长鉴权评估入口 `POST /api/parent/proactive/evaluate`；
   - `POST /api/household/broadcast` 支持 `respect_silence_governor: true`，按安静时段、专注态、打断退避与每日预算统一拦阻非紧急主动打扰。
