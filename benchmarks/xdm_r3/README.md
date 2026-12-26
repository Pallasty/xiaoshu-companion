# XDM-R3A：Qwen4 与 Muse Glimmer 的原生预填充能力审计

**结论：两套本地 GGUF 均可进入 R3-B 离线探针实验。** 在本机 llama.cpp CPU 路径上，一次处理给定后缀就能同时读取最后有效 token 的末层表征、指定中间层输入和完整词表 logits。未采样、未生成答案。此处只验证接口和短前缀重放，不评判模型能力、预算预测精度、吞吐或是否适合上线。

## 如何复核

从项目根目录执行。依赖 Linux、Python 3.11+、`bwrap`、C++17 和**相互匹配且可信**的 llama.cpp 源码、头文件与动态库。本次使用 `/4TNVMe3/xiaoshu-companion-runtime`，可用 `--runtime` 指定同布局根目录。源码位于 `src/llama.cpp`（本机检出 `6a72ead8115d17ffe8d37bd32d49cd1135548f96`），动态库来自其中 `build-vulkan/bin`，`llama_version()` 报 `1.2.0-dev`。不是所有 llama.cpp 版本都提供这里的批处理与中间层接口。

```bash
python3 scripts/audit_xdm_r3.py                          # 默认只检查两个模型的 GGUF 头和张量范围
python3 scripts/audit_xdm_r3.py --model muse --prefill  # 单独跑 Muse
python3 scripts/audit_xdm_r3.py --model qwen4 --prefill
python3 scripts/audit_xdm_r3.py --prefill              # 两模型顺序运行，不共用状态
bash scripts/verify_memory.sh tests/test_xdm_r3.py      # 不需要大模型的契约测试
```

[入口](../../scripts/audit_xdm_r3.py) 将 [C++ 探针](prefill.cpp) 编译到临时目录，按固定文件清单只读挂载模型，保留 Qwen 第二分片的逻辑文件名。不允许分片链接指向模型目录外。运行时隔离网络、主目录和 GPU 设备，不连接服务，不改线上配置；隔离、编译或验证失败均非零退出，不回退到裸机推理。`--prefill` 才映射真实权重，请预留足够主存和 I/O。只输出汇总 JSON，不落盘向量、词表分数或序列快照。常规回归只检查已提交摘要与执行边界，真实权重的验证要显式运行 `--prefill`。

## 实测证据

完整摘要：[cpu_audit.json](cpu_audit.json)。一条固定合成中文题，不加聊天模板，两套分词器恰好都得到 16 个 token（不表示 token ID 相同）。CPU 4 线程、mmap、`n_ctx=512`、`n_batch=n_ubatch=64`、`pooling=NONE`、无 GPU 卸载、无视觉投影。

| 项目 | Qwen4-35B-A3B GSQ-RCO IQ3_XXS | Muse Glimmer 1.5 30B IQ3_XXS |
| --- | ---: | ---: |
| 架构 | `qwen4exp` | `muse-glimmer` |
| GGUF 文件总计 | 34.74 GiB（含第二分片） | 10.51 GiB |
| 层数 / 采样层输入索引（从 0 开始） | 40 / 20 | 52 / 26 |
| 中间层输入 / 末层向量宽度 | 2,048 / 2,048 | 6,656 / 6,656 |
| 完整 logits 宽度 | 248,320 | 202,048 |
| 前 8 token 序列快照 | 66,364,940 B | 427,480 B |
| 重放最大绝对误差（中间 / 末层 / logits） | 0 / 0 / 0 | 0 / 0 / 0 |

* **实际量化**：Muse 的 `general.file_type=14` 在此版 `llama.h` 对应 Q4_K_S，并非 IQ3_XXS 的 23。但 312 个 IQ3_XXS 张量占全部张量字节 **84.86%**，另外有 Q4_K、Q8_0、F32。按以 IQ3_XXS 为主的混合量化记录，检查其字节占比超过一半。Qwen4 第一分片标 23，实际含多种 IQ 格式，第二分片为单个 Q8_0 ngram 张量。`parameters` 为 `llama_model_n_params` 返回的元素数（含附加张量），不代表每个 token 的激活参数量；文件大小也不是显存用量。
* **表征语义**：`llama_set_embeddings_layer_inp` / `llama_get_embeddings_layer_inp` 取的是指定层的**输入**。`src/models/qwen4exp.cpp` 默认对多路残差取均值，末层为最终混合器输出；`src/models/muse-glimmer.cpp` 使用层输入残差和最终归一化输出。不能跨模型直接拼接或共享同一线性头。`llama_get_embeddings_ith(-1)` 与 `llama_get_logits_ith(-1)` 来自同一后缀批次。只观测一个中间层，仍计算完整网络，包括 LM head，**没有实现提前退出**。
* **序列重放**：将一次分词后的 ID 切成 8+8，`llama_process(...DECODE...)` 在这里仅执行给定 token 的前向计算。保存前缀序列 → 处理后缀 → 清空内存 → 恢复前缀 → 重放同一后缀。要求位置、读写长度正确，向量非恒定、有限且相对前缀有变化；重放各输出最大绝对差不超过 `1e-5`。快照是序列状态而非纯 KV 或总内存；没有验证一次性全量前向等价、不同模板、跨上下文、长序列或跨模型复用。

## 与线上小舒的边界

[服务启动脚本](../../scripts/run_qwen4.sh) 使用 Vulkan、视觉投影、量化 KV 和单槽聊天配置，不启用 `--embeddings`。此版本 `tools/server/server-context.cpp` 的 `handle_embeddings_impl` 要求该开关；`/v1/embeddings` 还限制池化方式。聊天接口的生成 token 概率也不是预填充后的全词表原始 logits。**不能假设现有 HTTP 接口直接暴露这些张量或序列状态**。不为实验切换服务或在线加载 Muse。

[路由器](../../server/router.py) 会用 `chat_template_kwargs` 切换思考模式，可能改变实际输入前缀。即使同一个模型，也必须先核实模板、token ID、位置、前缀和会话隔离，不可据本次重放承诺在线复用。优先研究同上下文直接读取，不在请求路径上默认复制整份快照。

## 下一步 R3-B（尚未运行）

1. 延用 [v2](../xacr_v2/README.md) 的整主题拆分、相同文本与本地上限，先在 train 小样本上估算成本；逐模型单独提取末层和中间层特征，训练前不读 test 指标。
2. 与 [R2](../xacr_v2/XDM_R2.md) 及 `linear_v2` 对照。按模型和层分别训练任务、难度、预算头；候选 logits 另做单 token 标签可用性检查，不跨词表比较原始分数。
3. 记录增量时延、峰值内存和配对预算错误。只用 dev 做取舍；即使合成预算命中提高，也不等于局部思考或出云的真实收益。真实质量盲评、服务改造和提前退出需另行决策。
