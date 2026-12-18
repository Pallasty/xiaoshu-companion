# 小树具身移动交互节点 — 架构与三阶段落地规划

日期：2026-12-18  
仓库位置：`/Data/CascadeProjects/xiaoshu-companion`  
运行与模型目录：`/4TNVMe3/xiaoshu-companion-runtime`

## 1. 目标与边界

### 核心场景
7–12 岁孩子拿着局域网内的手机或平板，与主机上的主节点实时语音互动：
- 获取孩子语音（阶段 1）、按需表情与周围环境画面（阶段 2）；
- 由本地模型先做快速决策与推理，判定直接回应还是调用云端模型深度推理；
- 将结论以具身形象、可视化卡片和语音形式反馈到手机/平板；
- 放置于四轮载具上时，通过独立安全控制域输出高层移动意图（跟随/定点引导/急停）（阶段 3）。

### 已确认的三大架构边界
1. **独立仓库 + 调用 Agent-Bridge**：不耦合 AB 主仓 Rust 构建与治理门，通过本地 HTTP (`127.0.0.1:7878`) 桥接小树身份与记忆。
2. **设备分级**：阶段 1–2 使用较新 Android 手机或荣耀平板（局域网 HTTPS PWA）；两台旧 Moto (Android 4.4 / ~800 MiB RAM) 保留给阶段 3 载具副节点或轻量传感器。
3. **本机资源分配**：
   - **AMD Instinct MI50 (16 GiB VRAM, Vulkan1)**：常驻本地快推理与路由模型（阶段 1 `qwen2.5-3b-instruct-q4_k_m.gguf`，后续可升级 7B/8B 或 VLM）。
   - **双路 Xeon Gold 6138 (80 线程, AVX-512) + 561 GiB RAM**：本地 ASR (`faster-whisper small int8`)、本地中文 TTS (`Kokoro v1.0 ONNX + misaki ZHG2P`)、WebSocket 服务、安全过滤与 `codex exec` 慢路径调度。
   - **AMD Radeon PRO WX 3200 (4 GiB)**：专供桌面显示，不承接推理。
   - **云端深度推理**：阶段 1 采用本地 CLI `codex exec --sandbox read-only --ephemeral`（并保留 OpenAI 兼容 HTTP 适配接口）。

---

## 2. 阶段 1 验收标准（当前交付）

1. 平板/手机通过局域网 HTTPS 打开全屏 PWA，看到具身形象（`idle / listening / thinking / speaking / stopped`）与醒目的「说话」「停止」按钮。
2. 语音链路闭环：16kHz 音频 → 本地 ASR → 确定性安全检查 → MI50 快路由 → 本地 TTS 流式返回播放。
3. 双路路由生效：简单对话由 MI50 直接回答；复杂问题先由 MI50 播报过渡语，同时异步调用 `codex exec` 并将深度结论以语音 + 卡片返回。
4. 随时可打断与急停：点击停止或说出急停词立即停止播音、终止在途 `codex exec` 子进程，回到安全静止态。
5. 隐私与儿童护栏：原始音频仅在局域网主机处理，不上传云端；输出经过儿童友好与口语清洗后再合成语音。

---

## 3. 阶段 2 预留接口（视觉与可视化内容）

- 手机端按需拍照/抽帧（仅在孩子显式触发“你看这个”或获准窗口内采集，默认关闭摄像头）。
- 服务端 `router.py` 的 `TurnInput` 预留 `image_paths: list[str]` 字段，阶段 2 可同时对接本地 MI50 VLM 和 `codex exec -i <image>`。
- 屏幕卡片协议已内建 `card: {title, points, kind}`，阶段 2 可直接扩展图文、步骤清单和趣味配图。

## 4. 阶段 3 预留接口（四轮载具安全域）

- 主节点仅下发高层意图：`{"intent": "stop" | "follow_slow" | "guide_to_zone", "target_zone": "...", "max_speed_mps": 0.3, "lease_ms": 3000}`。
- 手机/底盘本地硬安全层（不依赖大模型或网络）：
  - 断联 > 1.5s 自动停车；
  - 任何急停词/触摸停止按钮立即切断电机；
  - 超声/红外避障硬优先于跟随与引导。
