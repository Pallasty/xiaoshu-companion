# Xiaoshu Companion (小树具身移动交互节点)

面向 7–12 岁儿童的局域网实时具身交互系统：手机/平板作为移动感知与投影节点，局域网主机负责本地快速语音推理与路由，必要时按需调用云端深度推理（当前通过 `codex exec`），并复用 Agent-Bridge 的身份与记忆能力。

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

## 原始阶段规划

- **阶段 1**：局域网实时语音 + 全屏具身形象 + MI50 快路径 + `codex exec` 慢路径 + 一键打断/停止 + AB 记忆桥。
- **阶段 2**：按需前置/环境抽帧 + 本地 VLM 理解 + 屏幕可视化图文/步骤卡片 + 家长隐私开关。
- **阶段 3**：四轮载具独立安全控制域（高层意图、低速上限、本地避障、断联/口令硬急停）。

详见 `docs/ARCHITECTURE_AND_PLAN.md`。
