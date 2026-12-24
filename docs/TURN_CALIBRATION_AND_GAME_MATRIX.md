# Smart Turn 家庭停顿校准与多游戏共学矩阵接入指南（Wave 3 · 3E）

- **适用基线**：`xiaoshu-companion` Wave 3 第二批（`3E`）
- **现网默认策略**：`XIAOSHU_TURN_DETECTOR` **默认保持 `vad`（关闭 Smart Turn）**；只有家庭自愿录音通过硬准入门禁并输出 `recommend_enable: true` 后，才可由家长显式开启。

---

## 一、Smart Turn 家庭停顿临时校准

### 1. 为什么要做家庭停顿校准
`docs/TURN_DETECTION.md` 在 W2 阶段仅使用 8 条启发式切分音频做烟测，发现模型在中途截断样本上仍有较高误判风险。北极星指标要求语音对话**误打断率严格 `< 5%`**，因此绝不能直接用启发式烟测或默认阈值 `0.5` 切到现网，而必须在真实客厅/书房底噪下按人群档位（`child_relaxed`、`standard`、`elder_slow`）做临时校准。

### 2. 隐私与销毁承诺（零落盘硬不变式）
1. **全程内存解码**：`server/turn_calibration.py` 与 `scripts/calibrate_turn_detector.py` 仅将临时 WAV 读入内存解码为 16 kHz 单声道 float32，单次推理得到标量概率 `p_complete` 后立即释放音频缓冲区引用。
2. **绝不拷贝或持久化原始录音**：校准流程不写入任何数据库、缓存目录、日志或中间音频文件；输出 JSON 报告显式包含：
   ```json
   "privacy": {
     "raw_audio_persisted": false,
     "in_memory_only": true,
     "paths_redacted": true
   }
   ```
3. **路径脱敏**：聚合报告仅保留计数、比率、分位数与推荐参数，绝不包含原始文件名或本地目录路径。
4. **用完即毁**：校准完成后，操作者应立即删除临时录音目录（例如 `rm -rf /tmp/xiaoshu_pause_cal`）。

### 3. 自愿家庭录音临时校准操作步骤

#### 步骤 A：准备临时标注目录（或 JSONL 清单）
在 `/tmp` 下建立临时目录（切勿放在 Git 仓库或持久存储中）：

```text
/tmp/xiaoshu_pause_cal/
├── child_relaxed/
│   ├── complete/     # 完整说完后自然停顿的 16-bit PCM WAV（建议 ≥ 20 条）
│   └── incomplete/   # 思考中停顿、随后还要继续说的 WAV（建议 ≥ 20 条）
├── standard/
│   ├── complete/
│   └── incomplete/
└── elder_slow/
    ├── complete/
    └── incomplete/
```

如需同时评估 `max_wait_ms` 对长思考停顿的超时截断，可使用 JSONL 清单（`--manifest`）附带真实思考停顿时长 `pause_ms`：

```json
{"path": "child_relaxed/complete/c01.wav", "profile": "child_relaxed", "label": "complete"}
{"path": "child_relaxed/incomplete/i01.wav", "profile": "child_relaxed", "label": "incomplete", "pause_ms": 1850}
```

#### 步骤 B：运行内存校准器
```bash
# 使用真实 CPU ONNX 权重（自动校验 SHA-256）
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/calibrate_turn_detector.py \
  --input-dir /tmp/xiaoshu_pause_cal \
  --json-out /tmp/turn_calibration_summary.json

# 无权重环境仅做流程干跑（不可作为上线依据）
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/calibrate_turn_detector.py \
  --input-dir /tmp/xiaoshu_pause_cal \
  --scorer energy \
  --strict-exit
```

#### 步骤 C：核对硬准入门禁（全部满足才返回 `recommend_enable: true`）

| 门禁项 | 默认阈值 | 未达标时的失败标签 |
|---|---|---|
| 每类最低样本量 | `complete ≥ 20` 且 `incomplete ≥ 20`（按档位） | `insufficient_complete_samples` / `insufficient_incomplete_samples` |
| 误打断率（核心红线） | **严格 `< 0.05`**（含模型误判与 `pause_ms > max_wait_ms` 超时截断） | `false_interrupt_rate_exceeds_limit` |
| 尾延迟预算（P95 `extra_wait_ms`） | `standard ≤ 1200 ms`、`child_relaxed ≤ 2000 ms`、`elder_slow ≤ 2400 ms` | `p95_extra_wait_exceeds_budget` |
| 完整停顿召回率 | `complete_recall ≥ 0.80`（拒绝退化为死等 `max_wait_ms`） | `complete_recall_below_minimum` |

只要任一已评测档位未通过门禁，顶层报告强制返回：
- `"recommend_enable": false`
- `"fallback_mode": "vad"`
- 逐项 `failure_reasons`

#### 步骤 D：立即销毁临时录音
```bash
rm -rf /tmp/xiaoshu_pause_cal
```

---

## 二、多游戏共学矩阵与新游戏接入最小清单

小舒为所有局域网小游戏（HTML5/Canvas、Godot、Unity、Android/Python）提供统一双轨契约：

| 轨道 | 接口 | 适用场景 | 典型代表 |
|---|---|---|---|
| **主轨：Game Companion API v1** | `/api/v1/companion/*`（HTTP + SSE） | 引擎无关沙箱会话、画布视觉镜头、事件冷却解说、跨局 `game_memories` | `prism_optics`（《棱光星图》）、通用益智游戏 |
| **双轨/兼容轨：WS `game_context`** | `/ws/companion`（`hello` / `set_game_context` / `text_turn` / `audio_turn`） | 已有原生语音流客户端、需复用家庭成员切换与家长状态面板 | `lampgarden`（《汐灯圃》0.60）、《棱光星图》降级回退 |

### 新游戏接入 Game Companion API v1 最小清单

1. **合法 `game_id` 标识**：1–32 位小写字母、数字、下划线或短横线（正则 `^[a-z0-9][a-z0-9_-]{0,31}$`），如 `prism_optics`、`lampgarden`、`logic_puzzle_box`。
2. **启动探测与离线兜底**：先请求 `GET /api/v1/companion/health`（超时 ≤ 1.5 s）；不可达时自动回退本地静态提示或离线流程，**严禁阻塞游戏主循环**。
3. **建立沙箱会话**：调用 `POST /api/v1/companion/sessions`，保存 `session_id` 与 `session_token`（通过 `X-Companion-Token` 或 `Authorization: Bearer` 传递），退出时调用 `DELETE /api/v1/companion/sessions/{session_id}`。
4. **白名单与反剧透构造**：`game_context` 仅允许 7 个字段（`game_id`、`game_name`、`game_version`、`scene`、`spirit`、`mode`、`recent_summary`）；客户端绝不把求解器坐标、标准答案或通关步骤拼进 `recent_summary`，服务端 `normalize_game_context` 亦会丢弃一切非白名单字段并清洗控制字符。
5. **沙箱硬隔离不变式**：游戏回合固定 `allow_external_lookup=False`、`onkyo_l1_enabled=False`、`allow_cloud_vision=False`、`tool_executor=None`，绝不触发家电控制、桌面 CLI 或家长配置修改。
6. **事件解说防刷屏**：高频游戏事件走 `POST /api/v1/companion/event`，默认普通冷却 `6 s`（高优先级里程碑 `2 s`），冷却期内 `spoken: false, throttled: true`；`level_clear`/`victory`/`boss_defeat`/`achievement` 即使被节流也会自动沉淀到当前 `(member_id, game_id)` 的 `game_memories`。
7. **跨游戏记忆隔离**：读写 `/api/v1/companion/memory/{game_id}` 严格按 `(member_id, game_id)` 隔离，不同游戏与不同家庭成员之间互不可见。
8. **DuFlex 静默卡默认不抢话**：游戏伴随场景默认采用 `silent_card_only`（先出静默提示卡、不自动播报打断游玩），仅当玩家主动请求语音播报或传 `want_audio: true` 时合成音频。
9. **儿童反代劳护栏（W1 CDS）协同**：在已解锁的儿童会话中，直接索要答案会被尝试优先门拦截，引导说出自主尝试后最多开放 3/5 级苏格拉底提示预算，输出同时过非拟人情感防火墙。
10. **局域网 CORS 安全**：仅放行 `localhost`、`127.0.0.1` 与局域网私网来源，公网来源不返回 `Access-Control-Allow-Origin`。

---

## 三、《汐灯圃》0.60 迁移核对点（承 `docs/GAME_INTEGRATION_LAMPGARDEN.md`）

从 0.59.1（离线传声贝）升级至 0.60（在线小树共学 + 离线兜底）时，逐项核对：

- [ ] **权限最小化**：`AndroidManifest.xml` 仅新增 `android.permission.INTERNET`，不新增定位、通讯录、外部存储权限。
- [ ] **证书固定（SPKI Pinning）**：仅信任自家局域网主节点证书（`lan.crt` SPKI SHA-256），拒绝任意其他 TLS 站点。
- [ ] **探测与降级**：先探 `https://<lan-host>:8443/healthz`（或 `/api/v1/companion/health`）超时 `1.5 s`；离家/断网自动回退 0.59.1 离线传声贝，不阻塞开局。
- [ ] **白名单 `game_context`**：建连 `hello` 与切场景 `set_game_context` 均携带 `game_id: "lampgarden"`、`game_version: "0.60"`、`scene`、`spirit`、`mode`、`recent_summary`，离场时发 `set_game_context: null` 恢复常规对话。
- [ ] **家长状态可见性**：确认 `/api/parent/status` 的 `recent_turns` 正确标注 `game_id: "lampgarden"` 与 `game_scene`。
- [ ] **静默卡与打断**：验证游戏内默认静默卡不抢话，且按住说话/一键 `interrupt`/`stop` 响应干净。
- [ ] **双轨兼容**：如需跨局成就记忆与事件解说节流，可直接复用 `/api/v1/companion/event` 与 `/api/v1/companion/memory/lampgarden`（无需改动现有 `/ws/companion` 语音流）。
- [ ] **真机门禁**：先以测试包名 `org.tideglass.lampgarden.xiaoshudev` 在荣耀 Pad 完成在线往返与断网回退验证，再沿用正式签名升级至 `versionCode=66`（保留孩子主存档）。

---

## 四、隔离回归验证命令

```bash
./scripts/verify_memory.sh tests/test_turn_calibration.py tests/test_game_matrix_e2e.py
```
