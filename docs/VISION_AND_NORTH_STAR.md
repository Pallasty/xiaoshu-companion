# 小舒（Xiaoshu）愿景升级、北极星指标与设计目标

- **生效基线**：2026-12-23 · `xiaoshu-companion@a4afd14`（承设计板 `394 #7859`，含 21 项 AB 家庭共享核验目录、`rust/xiaoshu-media-core` 与新版 stage-first 四形象 UI）
- **权威边界**：本文档确立小舒中长期产品愿景、北极星指标、不可妥协护栏与并行演进路线；不改变 Codex 主会话云模型策略，不放宽开发库与家庭库物理隔离，不替代任何单阶段独立验收。

---

## 1. 升级后的总愿景

> **让小舒从「7–12 岁儿童局域网语音平板节点」进化为「隐私主权完全在家的常驻家庭智能体（Resident Family Subject）」**：
> 以 `Agent-Bridge` 为单一主体与承诺连续性底座，以家庭私有算力主机（MI50 + 80 核 Xeon + 561 GiB RAM）为本地认知与记忆中枢，以多台可逆终端与低成本物理载体为“身体”，成为**陪伴孩子反代劳成长、协助全家生活与创造、越用越离线也越懂家人的家庭伙伴**。

三大核心不变式（承 `agent-bridge/docs/design/RESIDENT_XIAOSHU_V0.md`）：
1. **常驻主体（Persistent Subject）**：身份、长期承诺、家庭记忆与审计责任归本地 AB 家庭分区所有，不绑定单一模型进程、CLI 会话或某块屏幕。
2. **间歇认知（Intermittent Cognition）**：本地 Qwen4 与核验技能负责高频低延迟主路径，云端主助手仅作为无状态黑盒教师/深思后端按权限与预算按需唤醒。
3. **可逆身体（Reversible Bodies）**：荣耀平板、家长桌面浮窗、手机卫星、房间低功耗小盒（ESP32-BOX）、四轮载具均是可替换表达端点，由 `embodiment_lease` 协调单点发声与安全边界。

---

## 2. 北极星指标与护栏

### 北极星指标（必须公开原始分子/分母，禁止以合成题冒充自然收益）
1. **本地零外发解决率（Offline Verified Resolution Rate）**：自然家庭任务中，无需云端模型调用、由本地核验技能或本机 Qwen4 独立正确完成的比例。
2. **儿童独立思考促进率（Anti-Substitution Rate）**：儿童学习/解谜类对话中，未直接泄露最终答案且成功引导孩子做出自主尝试或正确复述的比例（参照 CDS / Clarity 准则）。
3. **零重述跨端连续完成率（No-Restatement Continuity Rate）**：跨会话/跨成员确认/跨终端接续任务时，准确恢复该成员有效偏好或进度且无过期/串域召回的比例。
4. **首字自然交互延迟与误打断率（Turn-Taking Quality）**：语音对话中自然停顿误打断率（目标 < 5%）与端到端首字播报 P50/P95。

### 不可妥协护栏（零容忍红线）
- **四域零串扰**：`project:*` 开发主库、独立 `family/state.db`（`family:shared` / `family:member:<id>` / `family:parent`）与 30 天本地历史 `household.db` 物理分离；家庭信息严禁进入开发库或外部回放。
- **意图非授权**：本地模型分类标签与云端主助手输出均为**候选提议**，必须过确定性策略门、独立校验器或家长显式确认；严禁写入模型自由文本偏好或执行未核验动态代码。
- **物理安全三层铁律**：L0（只读）免确认，L1（可逆舒适）需家长授权且可即时撤销，L2（门锁/电源/载具移动/画面上云）强制确定性校验 + 家长显式授权或底盘独立硬件急停。
- **发展心理学红线**：儿童模式严禁情感排他绑定、谄媚迎合与作业直接代写；生物特征（声纹/活体人脸）仅作成员提示或低风险当次语音确认，**高危与家长配置始终依赖硬凭据**。

---

## 3. 五大战略支柱（设计目标）

| 支柱 | 目标定义 | 关键能力与参考来源 |
|---|---|---|
| **P1 · 常驻家庭主体与多端身体** | 同一小舒跨越平板、桌面、手机卫星与房间小盒，服务儿童/家长/老人三类视角 | 复用 AB `embodiment_lease`、`event_spine`、`lcc-face`、`android/agent-bridge-companion`；借鉴 PAL 手机卫星/全屋广播与 `openfang` Hands 有界家庭助手 |
| **P2 · 反代劳共学与家庭创造闭环** | 学—玩—创合一：启发式陪学 + 游戏科学实验 + 绘本与手作共创 | 引入 CDS（尝试优先门 / ≤3/5 提示预算 / 去拟人防火墙）+ Clarity 评估；联动 `prism-optics-arcade`（《棱光星图》）、《汐灯圃》、`story-reader` 多角色声线、`photocraft-agent-tools` 离线创意工坊 |
| **P3 · 可验证、可蒸馏、可自修正能力编译器** | 云端教师每教一次新能力，经校验与非回归测试沉淀为本地毫秒级零成本技能 | 在现有 `verified.py` / `methods.py` / `skill_catalog.py` 上引入 **Skill-V**（可证伪契约 + 适用性过滤 + 边界修订）、**D-Skill / SKILL-KD**（对比蒸馏）、**SkillSmith**（反模式否决表）及借鉴 `openkoi` 的受限沙箱执行 |
| **P4 · 懂分寸的自然对话与双时效陪伴** | 告别对讲机停顿误打断，保存跨年成长脉络，做到“该安静时隐身” | 近期接入 **Smart Turn v3.2**（8MB ONNX CPU）；中期评估 **MiniCPM-o 5.5 / `llama.cpp-omni`** 与 DuFlex 静默卡片分流；记忆引入 **Graphiti 双时效边**（`t_valid`/`t_invalid`）+ **Hindsight 证据计数** + 家庭区夜间本机 Qwen4 整理提案；主动性受 **StreamDLM** 沉默优先基准约束 |
| **P5 · 隐私主权可控的复合感知与物理具身** | 客厅多人无感识别（不越权）+ 局域网全屋控制 + 低成本物理载体 | 评估 **OfflineID**（9.1MB 被动活体）+ **DeepTalk-ASD**（唇动+`sherpa-onnx` 声纹融合）；打通局域网 **Home Assistant MCP**；分步落地 **ESP32-S3-BOX-3**（阶段 2.5 静态房间体）与 **OpenBot RTR-520 + 旧 Moto**（阶段 3 独立硬急停四轮载具） |

---

## 4. 三步务实推进节奏

- **Wave 1（近期 · 1–2 周，6 条并行工作流，零主干冲突）**：
  - `W1` 儿童发展护栏（CDS 尝试优先 + 提示预算 + 去拟人防火墙）独立模块；
  - `W2` 自然轮次检测（Smart Turn v3.2 ONNX / 可插拔 `TurnDetector`）独立模块与 CPU 基准；
  - `W3` Skill-V 可证伪契约 + 反模式否决 + 双时效/证据计数家庭记忆原型；
  - `W4` 跨仓接入 `prism-optics-arcade`（《棱光星图》）`game_context` 光学共学桥接；
  - `W5` 复用 `story-reader`（多角色绘本导演）与 `photocraft-agent-tools`（离线创意工坊）可选适配器；
  - `W6` 隔离探针调研（OfflineID + DeepTalk-ASD、MiniCPM-o 5.5 / `llama.cpp-omni` MI50 适配、Home Assistant MCP + ESP32-BOX 拓扑方案）。
- **Wave 2（集成闸门 · `W-INT`）**：
  - 单一集成会话按 `W3 → W1 → W2 → W5` 顺序将已通过各自单测的模块接入 `server/app.py` / `server/router.py` / `web/*`，执行 `scripts/verify_memory.sh` 双路全量回归、独立新会话验收与空闲灰度重启。
- **Wave 3（中期 · 1–2 月 & 远期 · 3–6 月）**：
  - 接通 AB `embodiment_lease` 多端卫星/广播与局域网 Home Assistant MCP；根据 W6 探针实测决定是否落地复合识别、MiniCPM-o 5.5 替换路径、ESP32-S3-BOX-3 桌面体与 OpenBot RTR-520 阶段 3 载具；基于真实成人/家庭任务流启动 D-Skill 离线师生蒸馏。
