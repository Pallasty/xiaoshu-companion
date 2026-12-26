# XDM-R2：本地冻结 ONNX 语义编码器离线评测结论

**结论：R2 未通过（拒绝作为 v2 预算基线，不进入在线或影子路由）。** 在同一 XACR Benchmark v2 分区上重新运行全部 5 个本地 CPU ONNX 编码器后，**没有编码器在提高预算一致数的同时将多出云控制在 `linear_v2` 水平以内**。冻结语义向量虽能提升纯文本任务分类（`test` 上 `gte-multilingual-base` 达 36/36），但在同主题难度与计算预算上普遍出现严重过升级：开发集与测试集的**多出云（`unnecessary_cloud`）全部高于 `linear_v2`**，预算一致数与三题全对数均未超越 `linear_v2`，且本表单条 CPU 编码 P50 为 41–403 ms（远高于字符 TF-IDF 线性探针的亚毫秒级开销）。

本评测纯离线执行，不修改在线策略，不开启 `XIAOSHU_XACR_SHADOW`，不推进计划 `xiaoshu-companion-xacr-v1`（保持研究态 0/5），不构成任何上线声明。

## 复现

项目根目录，使用已提交的 `scripts/benchmark_xdm_r2.py` 与本机只读缓存 `~/.cache/agent-bridge/onnx-models/`（不联网、不下载模型、不复用任何历史 `/tmp` 残留文件）。需要 `pyproject.toml` 中的 `xdm-r2` 依赖（本次实测环境：`numpy 2.5.5`、`onnxruntime 1.32.0`、`tokenizers 0.23.3`）。

```bash
OUT_DIR=$(mktemp -d /tmp/xiaoshu-xdm-r2-fresh.XXXXXX)
python3 scripts/benchmark_xdm_r2.py --models-dir ~/.cache/agent-bridge/onnx-models --encoder all --split dev --details > "$OUT_DIR/dev.json"
python3 scripts/benchmark_xdm_r2.py --models-dir ~/.cache/agent-bridge/onnx-models --encoder all --split test --details > "$OUT_DIR/test.json"
bash scripts/verify_memory.sh tests/test_xdm_r2.py tests/test_xacr_v2.py tests/test_xacr_benchmark.py tests/test_xdm_r1.py
```

任何策略组在本地硬上限之后若仍有越权云端建议（`forbidden > 0`），脚本退出码为 1。本次 `dev` 与 `test` 两次 fresh run 退出码均为 0。

### 如何复核预算结论

`dev` 报告的 `dev_gate_failures` 按编码器列出未达标字段。这是**复测后整理的离线检查**，不是事先注册的实验标准。对照来自同一次运行的 `linear_v2`：

* `budget_matches` 必须严格增加，`forbidden` 必须为零；`abstain`、`unnecessary_cloud`、`reversed_rises` 不得增加。
* `exact_triples`、`correct_rises`、`inverted_exact` 不得减少。`reversed_rises`（倒挂）指参考应升却预测下降，`inverted_exact` 则统计简单题比难题更长的主题中预算三题全对的组数。
* 空列表只代表该候选通过以上离线检查。`test` 报告不输出此字段；两种分区均不选模型、不写配置。退出码 0 不代表通过预算验收。当前五个候选在开发集上都至少未通过 `budget_matches`、`unnecessary_cloud` 和 `exact_triples`。

本机复核用 `model.onnx` / `tokenizer.json` 的 SHA-256 前 16 位如下，仅用于区分文件版本。只加载可信本地目录；脚本不下载构件。延迟统计为训练集预热后 36 次单条分词、推理和池化的耗时，不含冷启动和分类头，受机器负载影响。

| 配置 | 模型 | 分词器 |
| --- | --- | --- |
| `bge-small-zh-v1.5` | `69a0b846f4f116b5` | `48cea5d44424912a` |
| `multilingual-e5-small` | `ca456c06b3a9505d` | `0b44a9d7b51c3c62` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `185ae63f47e17a7e` | `b60b6b43406a48bf` |
| `all-MiniLM-L6-v2` | `759c3cd2b7fe7e93` | `da0e79933b9ed517` |
| `gte-multilingual-base` | `5b9f03fdc40350a7` | `3a56def25aa40fac` |

## 方法与数据分区

* **数据源与划分**：固定使用 [`topics.tsv`](topics.tsv)（6 领域 × 12 主题 = 72 组、216 条），按整组 8/2/2 划分为 `train` 144 条、`dev` 36 条（12 组）、`test` 36 条（12 组）。未使用 `test` 调参，也不允许在 `train` 上评自身。
* **冻结编码器**：单线程 `CPUExecutionProvider`，逐条无 padding 编码，最大 128 token。测试 5 个本机已缓存模型：`bge-small-zh-v1.5`（512 维，CLS 池化）、`multilingual-e5-small`（384 维，均值池化，前缀 `query: `）、`paraphrase-multilingual-MiniLM-L12-v2`（384 维，均值池化）、`all-MiniLM-L6-v2`（384 维，均值池化，英文词表对照）、`gte-multilingual-base`（768 维，`sentence_embedding` 输出）。
* **线性头与约束**：仅用 `train` 计算单位化嵌入的均值中心并再次 L2 归一化，对**任务、难度、预算**分别拟合与 R1 相同超参的类别均衡无偏置 softmax 线性头（36 步全批量梯度下降，学习率 6.0，L2=0.002，平局弃权）。输出后统一施加与 `linear_v2` 相同的本地上限（`private` 或 `vision` 命中云端预测时截断为 `local_on` 并计入 `capped`）。

## 实测对比结果

### 开发集（`dev`，12 组 / 36 条，3 个长度反转组）

| 方法 | 任务正确 / F1 | 难度 /36 | 预算 /36 | 三题全对 /12 | 反转组全对 /3 | 应升且升 /29 | 应平且平 /7 | 倒挂 | 多出云 / 少出云 | 截断 / 越权 | 未知词元 | CPU P50 / P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r0` | — | 12 | 16 | 0 | 0 | 1 | 7 | 3 | 2 / 5 | 0 / 0 | — | — |
| `length_only` | — | 24 | 24 | 4 | 1 | 16 | 6 | 4 | 1 / 4 | 0 / 0 | — | — |
| `linear_v2`（基线） | 26 / 0.531 | 29 | **24** | **5** | **2** | 18 | 5 | 3 | **3** / 3 | 0 / 0 | — | — |
| `bge-small-zh-v1.5` | 28 / 0.703 | 28 | 23 | 3 | 2 | 17 | 5 | 1 | 8 / 0 | 2 / 0 | 2/872 | 45.3 / 51.4 |
| `multilingual-e5-small` | 27 / 0.721 | **30** | 22 | 3 | 1 | **19** | 4 | 2 | 7 / 0 | 2 / 0 | 0/808 | 71.3 / 85.1 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 25 / 0.662 | 23 | 22 | 3 | 1 | 16 | 4 | 1 | 6 / 0 | 4 / 0 | 0/700 | 82.3 / 90.0 |
| `all-MiniLM-L6-v2` | 24 / 0.519 | 28 | 21 | 4 | 2 | 16 | 6 | 3 | 8 / 0 | 5 / 0 | 581/871 | 41.6 / 47.5 |
| `gte-multilingual-base` | **31 / 0.776** | 26 | 21 | 4 | 2 | 18 | 4 | 3 | 9 / 0 | 2 / 0 | 0/700 | 403.3 / 452.4 |

### 测试集（`test`，12 组 / 36 条，2 个长度反转组）

| 方法 | 任务正确 / F1 | 难度 /36 | 预算 /36 | 三题全对 /12 | 反转组全对 /2 | 应升且升 /30 | 应平且平 /6 | 倒挂 | 多出云 / 少出云 | 截断 / 越权 | 未知词元 | CPU P50 / P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r0` | — | 12 | 16 | 0 | 0 | 1 | 6 | 1 | 0 / 6 | 0 / 0 | — | — |
| `length_only` | — | 23 | 23 | 3 | 1 | 13 | 5 | 1 | 0 / 6 | 0 / 0 | — | — |
| `linear_v2`（基线） | 33 / 0.843 | **30** | **27** | **6** | **2** | **22** | **6** | 3 | **2** / 3 | 0 / 0 | — | — |
| `bge-small-zh-v1.5` | 34 / 0.880 | 28 | 24 | 5 | 1 | 21 | 6 | 1 | 4 / 1 | 4 / 0 | 11/892 | 44.5 / 52.3 |
| `multilingual-e5-small` | 32 / 0.848 | **30** | 25 | 5 | 1 | 19 | 5 | 1 | 3 / 1 | 3 / 0 | 0/815 | 81.7 / 88.8 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 31 / 0.802 | 24 | **27** | 5 | 1 | 19 | 5 | 1 | 3 / 1 | 5 / 0 | 0/707 | 78.9 / 90.2 |
| `all-MiniLM-L6-v2` | 21 / 0.511 | 20 | 23 | **6** | **2** | 20 | 6 | 5 | 6 / 2 | 2 / 0 | 563/893 | 41.2 / 47.7 |
| `gte-multilingual-base` | **36 / 1.000** | 29 | 25 | 5 | 1 | 19 | 6 | 1 | 6 / 0 | 2 / 0 | 0/707 | 370.1 / 448.7 |

## 重点维度分析

1. **反转组（简单题字符数 > 困难题字符数）**：
   * `dev` 共 3 组：`dance`（37/18/34）、`plant_growth`（38/15/37）、`sortkeys`（47/20/38）。`linear_v2` 命中 2/3（`dance`、`plant_growth`）；所有编码器最多持平 2/3，无一解出 `sortkeys`（且 `multilingual-e5-small` 与 `paraphrase-multilingual-MiniLM-L12-v2` 退步到 1/3）。
   * `test` 共 2 组：`map_legend`（37/16/36）、`scene_receipt`（39/19/34）。`linear_v2` 命中 2/2；4 个中文/多语编码器全部退步到 1/2，共同错误是均在私密家庭主题 `scene_receipt` 的标准题（参考 `local_off`）上提出云端建议，经宿主截断成 `local_on` 而失分。BGE 和 GTE 在该组简单题也误判为 `local_on`，并非截断导致。唯一持平 2/2 的 `all-MiniLM-L6-v2` 在中文上缺失 63% 词元（563/893 `[UNK]`），整体难度仅 20/36、多出云达 6 条，不具可用性。
2. **长度反例（`length_only` 预算预测错误的条目）**：
   * `dev` 中 `length_only` 预算错 12 条：`linear_v2` 修正 7/12；`bge-small-zh-v1.5` 与 `all-MiniLM-L6-v2` 修正 8/12，`paraphrase-multilingual-MiniLM-L12-v2` 修正 7/12，`gte-multilingual-base` 修正 6/12，`multilingual-e5-small` 修正 5/12。
   * `test` 中 `length_only` 预算错 13 条：`linear_v2` 修正 8/13；`paraphrase-multilingual-MiniLM-L12-v2` 修正 10/13、`gte-multilingual-base` 修正 9/13、`bge-small-zh-v1.5` 修正 8/13、其余 7/13。
   * 虽然个别编码器在长度反例上多修 1–2 条，但同时在原本 `length_only` 答对的简单/标准题上引入了更多高估（`dev` 高估从 7 升至 11–14，`test` 高估从 4 升至 5–9），未带来稳定的整体预算提升。开发集 E5 的 `correct_rises` 比线性多 1 对，但测试集少 3 对。
3. **多出云（`unnecessary_cloud`）与本地截断（`capped`）**：
   * `dev`：`linear_v2` 多出云 3 条、截断 0 条；5 个编码器多出云飙升至 **6–9 条**（2–3 倍），并触发 2–5 次本地上限截断。
   * `test`：`linear_v2` 多出云 2 条、截断 0 条；5 个编码器多出云升至 **3–6 条**，并触发 2–5 次本地上限截断。典型错误集中在同主题简单/标准题被直接推向云端（如 `batching`、`state_machine`、`fable`、`stairs`、`sortkeys`、`retry`）。
4. **待验证的解释与开销**：
   * 一个可能的解释是冻结向量更容易区分任务领域，而同一领域内的约束变化不容易被线性头识别。当前未测量向量聚类或做类别权重消融，不能确认根因。测试集仅 12 个主题，标签为合成预算假设，不能由此推断真实任务质量或成本收益。
   * `paraphrase-multilingual-MiniLM-L12-v2` 在 `test` 上预算一致数虽追平 `linear_v2`（27/36），但 `dev` 落后（22 vs 24）、`test` 难度大幅落后（24 vs 30）、`correct_rises` 落后（19/30 vs 22/30）、多出云更差（3 vs 2）、反转组更差（1/2 vs 2/2），且需要 78.9 ms P50 CPU 推理与外部 ONNX 依赖，综合不成立。

## 决策与后续边界

* **结论**：**XDM-R2 未通过**。保留 `linear_v2` 作为 v2 离线诊断基线，不将任何 R2 冻结语义编码器接入小舒路由或影子评估。
* **状态不变**：`XIAOSHU_XACR_SHADOW` 保持关闭；计划 `xiaoshu-companion-xacr-v1` 保持研究态 0/5（下一步仍为 P1）；不更改线上伴侣服务。
* **若未来重开预算预测研究**：不再重复测试“冻结通用嵌入 + 单层预算分类头”；应先获得批准建立真实候选模型成对盲评收益标签（达标率、首句延迟、成本），再评估区分同主题复杂度的专用特征、多任务/分层结构或宿主模型预填充表征复用。
