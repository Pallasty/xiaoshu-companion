# Wave 4A：客厅复合身份识别（LR-ASD ONNX 活跃说话人检测）

- **所属阶段**：小舒愿景升级 Wave 4 首批 · `4A`（`feat/w4a-lrasd-speaker`）
- **隔离边界**：严格遵守 **Module-First, Wire-Later**，仅新增独立模块、拉取脚本、隔离单测与本文档；未触碰 `server/app.py`、`server/identity.py`、`server/portrait.py`、`web/*` 与正式库/服务，由单一集成闸门 `W4A-INT` 统一接线。

---

## 1. 上游来源与许可合规（承 W6 探针 A）

- **仅模块化直采 MIT 协议 LR-ASD 三件套 ONNX**（来源：`huyyxy/DeepTalk-ASD` commit `d503621d075b63d9fa8cc5d4a3ba59ce51bd7905`，上游权重版权为 MIT License `Copyright (c) 2025 Liao Junhua`）：
  - `audio_frontend.onnx`（`929,016` B，SHA-256 `a1b55df7...5cb3`）
  - `visual_frontend.onnx`（`1,603,451` B，SHA-256 `af8e213b...6e29`）
  - `av_backend.onnx`（`832,913` B，SHA-256 `13ec6c03...eb55`）
  - 总计约 **3.21 MiB**，存放于代码仓外 `/4TNVMe3/xiaoshu-companion-runtime/models/lrasd-v1/`。
- **零冲突、零非商用组件**：不安装 `deeptalk-asd`（避免强锁 `numpy==1.26.4` 与现网 `numpy 2.5.5` 冲突），也**绝不下载**非商用限制的 `InspireFace / Pikachu` 资源包；MFCC 特征由 `server/active_speaker.py` 内纯 NumPy/SciPy（`scipy.fft.dct`）直接提取。

---

## 2. 本机真实 CPU 实测基线（零 GPU / 零显存占用）

在现网运行 venv（`onnxruntime 1.32.0`、`numpy 2.5.5`、`scipy 1.18.1`，CPU 2 线程）下实测：
- **冷加载（含 3 文件 SHA-256 校验）**：`137.11 ms`
- **单人 10 帧（0.4 s）轨迹推理**：`P50 = 52.0 ms`、`P95 = 74.0 ms`（输出 `(10,)` 逐帧活跃分数）

---

## 3. 不可妥协安全与隐私不变式

1. **硬权限上限（仅 T1 轻提示）**：
   - `GRANTS_PERSONAL_MEMORY = False`、`GRANTS_ADMIN_OR_L2 = False`、`T1_HINT_ONLY = True`；
   - `ActiveSpeakerDecision.__post_init__` 在构造期即强制拒绝任何试图开启 `grants_personal_memory=True` 或 `grants_admin_or_l2=True` 的调用；
   - 结果仅用于当次语音称呼、语速/主题建议与客厅多人消歧，**绝不自动解锁 15 分钟个人记忆锁，绝不授予家长密码或 L2 物理动作权限**。
2. **与 3B 被动活体串联（Fail-Closed）**：
   - 任何 `liveness_passed=False`（未过 `MiniFASNet-V2`）的候选人脸，即使 LR-ASD 分数最高也会被硬丢弃（`rejected_reason="liveness_failed"`）。
3. **防误判降级**：
   - 权重缺失、SHA-256 不匹配或推理异常 → 返回 `ok=False, degraded=True, active_track_id=None`；
   - 静音音频（RMS 低于噪声门限）→ 返回 `active_track_id=None, reason="audio_silent"`；
   - 客厅多人分数接近（领先幅度 `< ambiguity_margin`）→ 返回 `active_track_id=None, reason="ambiguous_multi_speaker"`，绝不猜测归属；
   - 声纹冲突（`voiceprint_conflict=True`）强惩罚，且声纹不能把闭嘴/低视觉分候选抬升为活跃说话人。
4. **隐私零落盘**：原始音频与 `112×112` 灰度嘴部裁剪帧全程仅驻留内存，推理后立即释放；`decision.to_dict()` 不含任何图像/波形字节，显式输出 `privacy: {raw_media_persisted: false, in_memory_only: true}`。

---

## 4. 拉取与隔离回归命令

```bash
# 拉取并校验 MIT 三件套 ONNX（仅写运行时目录，不入 Git）
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/fetch_lrasd.py
/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python scripts/fetch_lrasd.py --verify-only

# 隔离单测（含真实 CPU ONNX 推理测试）
./scripts/verify_memory.sh tests/test_active_speaker.py
```

---

## 5. 给 `W4A-INT` 的最小侵入接线建议

1. 在 `CompanionRuntime.__init__` 挂载 `self.active_speaker = LivingRoomSpeakerResolver()`（缺权重时自动 `ready=False` 降级，零报错）；
2. 在 `/api/household/skills` 与 `/api/parent/status` 中以只读方式透出 `"active_speaker": RUNTIME.active_speaker.status()`；
3. 当单轮客厅语音携带多人脸帧与 16 kHz 音频时，先经 3B `liveness` 过滤，再调用 `RUNTIME.active_speaker.resolve(audio_16k, candidates)` 获取只读 T1 称呼/语速轻提示，严格保持 `authorized()`、`daily_access()` 与 15 分钟个人记忆锁逻辑零放宽。
