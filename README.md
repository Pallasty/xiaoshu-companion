# Xiaoshu Companion (小树具身移动交互节点)

面向 7–12 岁儿童的局域网实时具身交互系统：手机/平板作为移动感知与投影节点，局域网主机负责本地快速语音推理与路由，必要时按需调用云端深度推理（可选 `codex exec`、`freehand -p -` 等），并复用 Agent-Bridge 的身份与记忆能力。

成员辨认、家长授权和撤销步骤见[本机成员辨认](docs/LOCAL_IDENTITY.md)。

## 架构概览

```
[孩子手持手机 / 平板 (LAN HTTPS PWA)]
   │ 16kHz 语音 / 点击打断 / 一键停止
   ▼ WebSocket (WSS :8443)
[局域网主节点 (FastAPI + Xeon CPU + MI50 Vulkan)]
   ├── VAD + 本地 ASR (faster-whisper small int8, CPU)
   ├── 儿童安全护栏 & 急停拦截 (确定性规则)
   ├── 默认 Qwen4 直连本地 18082，按成员权限及预算选择深度后端
   ├── Kokoro 与可选 OmniVoice（18083）
   └── AB 身份与健康（7878）及独立家庭记忆分区（agent-cli --db）
```

[家庭记忆治理、离线回放与验收](docs/AB_MEMORY_GOVERNANCE.md)

## 快速启动

已由 systemd 托管时使用 `systemctl --user status xiaoshu-{qwen4,omnivoice,companion}` 检查服务，避免重复占用 8443。以下脚本供手动部署参考。

```bash
./scripts/start_all.sh
```

局域网访问地址（荣耀平板 / Android 手机浏览器打开，首次信任本地自签证书）：
- `https://192.168.1.9:8443/`
- 家长状态页：`https://192.168.1.9:8443/api/parent/status`

停止服务：
```bash
./scripts/stop_all.sh
```

## 家庭日用与家长任务窗口

参见 [家庭免锁、Internet 路由器与 Freehand 任务窗口](docs/HOME_OPERATIONS.md)。已有会话的授权查看、确认发送和路由器重启是独立能力，不由下面的 CLI 问答开关开启。

## 可选后端：Freehand CLI（无头文本问答）

1. 确认小树服务账户能执行 `freehand --version`（已核对 0.1.5）。默认路径是 `~/.local/bin/freehand`，也可用 `XIAOSHU_FREEHAND_BIN` 指定可执行文件。
2. **已有本机登录时无需重新配置。** 每次调用按以下顺序选择凭据，只选一次，不会在请求失败后换账号重试：

   - 服务运行用户的 `$FREEHAND_HOME`（默认 `~/.freehand`）：优先 ChatGPT 订阅登录，其次是 `freehand login openai` 保存的 `OPENAI_API_KEY`。
   - 旧版小树专用的 `${XIAOSHU_RUNTIME_DIR}/freehand` 登录。
   - 服务进程的 `OPENAI_API_KEY` 环境变量。

   仅在以上凭据都不可用时，面板才会提示以服务运行用户执行 `freehand login`（ChatGPT）或 `freehand login openai`（API 密钥），完成后刷新页面。服务用户和终端用户不同时，先确认服务账户及其 `FREEHAND_HOME`，不要将令牌粘贴到聊天框或复制凭据文件。检测只确认本地凭据状态，不联网验证额度或有效期。

   本机登录使用 Freehand Python 入口（uv/pip 的绝对解释器路径），只将原生 `auth.Store` 指向登录目录，以复用同一刷新锁和原子写入；不复制 `auth.json`，不导入个人配置、网关、MCP、技能或会话。每轮使用临时 `HOME` 和 `FREEHAND_HOME`，退出时清理。本后端只使用默认 OpenAI Responses 通道，已保存的 API 密钥调用可能按量计费。
3. 加载新版服务后，解锁家长高级配置，在深度后端或成员策略中选择 **Freehand CLI**，也可在重答时单次指定。需开启混合模式且成员有电脑端 Agent 权限；离线、预算、访客和本地隐私限制仍生效。自动路由不会主动选用 Freehand。要设为服务启动默认值，用 `XIAOSHU_CLOUD_BACKEND=freehand_cli`。

模型、思考强度和单轮超时可在面板独立保存，初始值分别为 `XIAOSHU_FREEHAND_MODEL=auto`（不传 `--model`）、`XIAOSHU_FREEHAND_EFFORT=low`、`XIAOSHU_FREEHAND_TIMEOUT=60`（秒，15–180）。

每轮以 `freehand -p -` 从标准输入读取本轮问题（问题本身会送至外部模型，不应输入隐私），不附带历史、姓名、长期记忆、语气备注、路由摘要或游戏状态，不预取外部链接。只解析标准输出中的最终小树 JSON 答复。不会续接个人会话、上传相机图片、挂载 MCP 或继承 Codex/Cursor 的工作区权限。Freehand 本身没有只读沙箱；本接入用独立工作目录、受限 PATH 和 `pre_bash` 拒绝钩子阻止命令执行，并非操作系统级沙箱。

会话打断、成员切换和工具调用去重的行为与限制见 [XSK 会话执行边界](docs/SESSION_KERNEL.md)。

[XACR 影子路由](docs/XACR_SHADOW.md)：`python scripts/replay_xacr.py` 可离线比较合成分档；本机会话对比默认关闭，不接管模型选择。

[XACR Benchmark v1](benchmarks/xacr_v1/README.md)：`python scripts/benchmark_xacr.py --split all` 在 240 条合成任务上比较路由、工具需求和授权边界。

[XACR Benchmark v2](benchmarks/xacr_v2/README.md)：`python3 scripts/benchmark_xacr_v2.py --probe` 比较同主题三档难度和计算预算，包含长度与线性分类对照。 [XDM-R2 复测](benchmarks/xacr_v2/XDM_R2.md)：五种本地 ONNX 编码器均未通过离线预算验收，保留线性对照。

[XDM-R3A 原生预填充审计](benchmarks/xdm_r3/README.md)：`python3 scripts/audit_xdm_r3.py` 默认只读检查 Qwen4 和 Muse Glimmer 1.5 30B 的 GGUF；加 `--prefill` 在隔离 CPU 上验证隐藏状态、logits 与同前缀重放。

[XDM-R3B 双层决策探针](benchmarks/xdm_r3/XDM_R3B.md)：在 v2 合成集对照 Qwen4 和 Muse 的中层输入与末层表征，仅作离线研究，不接管路由。

## 原始阶段规划

- **阶段 1**：局域网实时语音 + 全屏具身形象 + MI50 快路径 + `codex exec` 慢路径 + 一键打断/停止 + AB 记忆桥。
- **阶段 2**：按需前置/环境抽帧 + 本地 VLM 理解 + 屏幕可视化图文/步骤卡片 + 家长隐私开关。
- **阶段 3**：四轮载具独立安全控制域（高层意图、低速上限、本地避障、断联/口令硬急停）。

详见 `docs/ARCHITECTURE_AND_PLAN.md`。
