# 被动活体防伪（MiniFASNet-V2，Wave 3B）

状态：**已由 `W3-INT` 接到 `portrait._features`：YuNet 检出人脸后、SFace 提向量前做活体门。** 失败则 `extract_vectors` 返回空，身份探测锁回公开。本批不做 LR-ASD 唇动，不安装 `deeptalk-asd`。

## 它做什么

在现有 YuNet 人脸框之后、SFace 提特征之前，对每张脸做一次 **单帧被动活体**：判断画面更像真人、打印照片，还是屏幕翻拍。这是防伪门，不是身份凭据。

| 结果 | 允许 | 禁止 |
| --- | --- | --- |
| 活体通过 | 继续现有 **T1 成员提示**（称呼、当次公开对话线索） | 签发 15 分钟个人记忆锁；授予管理员 / L2 |
| 活体失败、缺模型、哈希不符、推理异常 | 视为 **不可靠观察**，锁回公开 | 把失败当成“未检测到攻击所以放行” |

`allows_t1_member_hint(result)` 仅在 `passed=True` 时为真。`grants_personal_memory_lock()` 与 `grants_admin_or_l2()` **恒为 False**。

## 文件

| 路径 | 作用 |
| --- | --- |
| `server/liveness.py` | CPU ONNX 推理、`check_liveness`、整帧多人脸门、授权上限 |
| `tests/test_liveness.py` | 合成图 / 空白图 / 打印与翻拍启发式样本；缺模型、哈希失败、低分、多人脸 |
| `scripts/fetch_minifasnet.py` | 下载并校验权重，写入运行时目录 |
| `docs/LIVENESS.md` | 本说明 |

集成后由 `server/portrait.py` 在提取特征前调用，身份授权策略仍由原 `server/identity.py` 负责。

## 模型

- 文件：`minifasnet_v2.onnx`（MiniFASNet-V2，`2.7_80x80`）
- 来源：Hugging Face `garciafido/minifasnet-v2-anti-spoofing-onnx`，由 `minivision-ai/Silent-Face-Anti-Spoofing` 的 Apache-2.0 权重导出
- 许可：Apache-2.0
- 大小：1,744,116 字节
- SHA-256（钉死）：`d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b`
- 存放：`/4TNVMe3/xiaoshu-companion-runtime/models/liveness-v1/`（不进 git）
- 覆盖路径：环境变量 `XIAOSHU_LIVENESS_MODEL`

下载：

```bash
python scripts/fetch_minifasnet.py
```

缺文件或哈希不符时，`check_liveness` **fail-closed**（`passed=False`），不会假装活体通过。

## 预处理与输出（按原仓库，不按二手模型卡）

Hugging Face 模型卡写了 `/255` 和 `[live, print, replay]`。原仓库与本机对这份 ONNX 的核对结果不同，本模块按原仓库实现：

1. 输入人脸框为 YuNet 风格 `[x, y, w, h, ...]`。
2. 按 `CropImage` 以 **2.7×** 边长绕框中心扩裁，越界则内移，再缩放到 80×80。
3. **BGR**，`float32`，像素保持 **0–255**。原仓库 `functional.to_tensor` 把 `/255` 注释掉了；二手模型卡写的 `/255` 会让这份 ONNX 的类别分布整体漂移。
4. NCHW `(1, 3, 80, 80)`，CPU `onnxruntime`，单线程。
5. 网络输出是 **logits**。类别：`0=print`，`1=live`，`2=replay`。先 softmax，再取 argmax。
6. 通过条件：标签为 `live` 且 live 概率 ≥ `0.50`。该阈值是首版工程值，尚未用家庭真人样本校准。

`check_liveness(image_bgr, face_box) -> LivenessResult(passed, label, score, elapsed_ms, reason)`。

`score` 是 live 类概率。`label` 为 `live` / `print` / `replay`；失败时也可能是 `unknown`。

多人脸用 `check_frame_liveness`：**任一张失败即整帧拒绝**。没有人脸同样 fail-closed。

## 授权分层

与 `docs/LOCAL_IDENTITY.md`、探针 A 一致：

- 人脸 / 声纹 / 活体都只是提示，不是凭据。
- 活体通过 ≠ 解锁个人记忆，≠ 管理员，≠ L2。
- 活体失败必须丢弃本次联合判断，回到公开模式。`W3-INT` 接线时应放在 `extract_vectors` 之前；失败则不要把该帧向量交给 `FaceVault.observe`。

## 性能

CPU only，不占用 MI50。模块内记录最近 128 次 `elapsed_ms` 的 P50 / P95。目标是活体额外耗时尽量小于 20 ms。合成路径上的实测数字写在 Wave 3B 收口回帖，不以文档宣称代替。

## 测试边界

- 只用合成图、空白图、打印网点启发式、屏幕条纹启发式。
- 不采集、不保存真人照片。
- MiniFASNet 假定输入已经是人脸 crop。纯随机噪声在本机实测可被判成 `live`，所以必须先过 YuNet；活体门不能单独当人脸检测器用。空白图在本机实测为 `replay`，fail-closed。
- 隔离回归：`bash scripts/verify_memory.sh tests/test_liveness.py`
- 权重不在磁盘时，真实模型用例跳过；缺模型 / 哈希失败用例仍然要红线失败关闭。

## W3-INT 接线要点

1. 在 `portrait._features` 检出人脸后、提 SFace 向量前调用活体门。
2. 任一张脸失败：整帧当作不可靠观察，锁回公开。
3. 不要改 `identity.decide` 的授权语义，不要让活体结果进入发锁或管理员路径。
4. 不要重启现网服务，除非集成闸门在空闲窗口执行。
