# XDM R4-D3D2C｜Muse 与 Qwen 的同题互补

基线 `b3abb6b`。见 [预注册协议](PROTOCOL.md)、[先导](pilot.json)、[评测](evaluation.json)、[规则对照](rules.json)。这是同一套已公开的合成题，**不是新的盲测**。没有训练、生产调度变更或执行工具。

## 结果

|批次|Muse low 严格通过|同题 Qwen 任一已测路径通过|事后并集|Muse 累计秒|输出 token|
|---|---:|---:|---:|---:|---:|
|development 先导|7/8|7/8|7/8|966.570|1563|
|evaluation|126/128|107/128|126/128|16926.133|27501|

先导对应 B2 开发批的 8 个 repeat，按任务摘要而非行号关联，只有 off、on。评测对应 B3 相同 128 题，64 题还有 schema-off。Muse 每题只请求一次，136 次均有可解析最终 JSON。Qwen 任一路径正确是**看过结果的上界**，不是一次 Qwen 请求或可部署选择器。

|评测参照|可比较|双方都对|仅 Muse 对|仅 Qwen 对|都不对|不可比|
|---|---:|---:|---:|---:|---:|---:|
|Qwen on|127|101|24|0|2|1|
|Qwen 所有已测路径|126|107|18|0|1|2|

Qwen 两道工具题有未完成路径，主表保留，完整配对四格排除。Muse 在其中一道通过，所以全量多通过 19 题，**严格可确认的互补只有 18 题**。先导没有观察到独有增益。不能由此推断任意任务、硬件或其他量化下的模型优劣。

|评测类别|Muse /16|Qwen 任一路径 /16|完整配对中仅 Muse 对|
|---|---:|---:|---:|
|数学|16|13|3|
|布尔条件|16|16|0|
|提取|16|16|0|
|结构化|16|16|0|
|排序|16|16|0|
|证据|16|11|5|
|图修复|16|13|3|
|工具提案|14|6|7|

工具提案逐字段复核：16 个对象的仓名和单号都匹配，14 次动作正确，两次仅动作错误。先导工具题也仅动作错误。后续应在**新来源**上比较同题完整生成、仅动作分类和确定性参数绑定；不要将本批当成独立训练集或拿来反复选参。

## 纯程序对照

`solve(prompt)` 仅消费公开题面，不传入任务 ID、类型、标准答案或裁判，完整匹配四类中文模板才回答。对 128 题作答 64 题，64/64 严格通过；另外 64 题弃权。包含 Qwen 所有已完成路径都没做对的 8 题（数学 3、证据 5），这 8 题 Muse 也答对，不可重复计收益。证据缺失/冲突输出业务拒绝，格式不明则算法弃权。这里的程序已知输入文法，不是通用自然语言求解器。

## 实机边界与复算

- Muse Glimmer 1.5 30B IQ3_XXS，GGUF 11285113248 字节，R3A 审计 `muse-glimmer`，IQ3_XXS 张量 9565151232 字节。文件实际 SHA-256 已在运行器外核对，见 `evaluation.json` 的 `expected_gguf_sha256`；采集器校验别名、构建、模板和槽数，**不**用别名代替文件校验。
- llama.cpp `6a72ead8115d17ffe8d37bd32d49cd1135548f96`，只读挂载模型与库，bwrap 禁用网络和 GPU，私有 Unix socket，`-a muse -ngl 0 --device none -t 20 -tb 20 -np 1 -c 4096 --no-webui --no-mmproj --jinja --no-warmup`。模板档位 low/medium/high/xhigh；low 不是关闭思考。与 GPU 上的 Qwen 不做速度排名，下载与评测并行也可能影响耗时。
- 另有 4 次不计分探针：要求输出整数 7，low、medium 返回 7，Schema 限定 5 返回 5；GBNF 限定 3 返回 HTTP 500（peg-native 格式不匹配）。不能据此认定所有 Grammar 都不支持。计分批次不使用额外约束。
- `pilot.jsonl` 和 `evaluation.jsonl` 仅含顺序对齐的标签和计量值，不包含题面、原回答、思考、任务 ID、批次号和私有路径。公开汇总不能替代私有记录重判。计划摘要约束一致性，不证明来源。

```bash
py=/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python
out=benchmarks/xdm_r4d3d2c
for split in pilot evaluation; do
  "$py" -B -m scripts.collect_xdm_r4d3d2c --split "$split"  # 仅打印计划
  "$py" -B -m scripts.benchmark_xdm_r4d3d2c --split "$split" --public "$out/$split.jsonl" | cmp - "$out/$split.json"
done
"$py" -B -m scripts.benchmark_xdm_r4d3d2c --rules | cmp - "$out/rules.json"
bash scripts/verify_memory.sh tests/test_xdm_r4d3d2c.py
```

私有重判用 `--trace` 替代 `--public`，加 `--rows` 导出脱敏 JSONL。正式批次已结束，复核无需重采。新实机采集要求 `--socket`、`--collect`（仓库外新文件）及 `--allow-local-muse` 同时提供。

## 扩展候选：仅下载，不代表跑分

[锁文件](models.json) 只列文本推理所需 GGUF，固定仓库 revision、字节和 LFS SHA-256。下载到外部运行目录，不提交权重、不执行远程仓库代码。当前只确认来源、元数据与本地后端架构标识，未验证完整加载、模板及质量。

- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) → [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5)，IQ2_XXS 五分片 **加同版 Engram IQ4_NL**，共 249400979751 字节；`deepseek41`，需要 `--ple`，不能以首片代表整模。
- [腾讯 Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) → [AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF/tree/a5fecdf3d22005a259ffb6ba1fbe79305bcf0847)，Q4_K_M 两分片，共 168347133664 字节；`hy_v4_flash`。遵守上游许可，未下载视觉投影器。

`"$py" -B -m scripts.weights_xdm_r4d3d2c ds` 或 `hy` 默认仅查大小；`--verify` 逐文件验证哈希，缺件或不一致返回非零。`--download` 仅用于确认旧进程结束后的显式下载/恢复，需要已有 huggingface_hub；不重复启动，遇到同名不符文件拒绝覆盖。缓存占用不代表已验证字节。研究服务与下载均不改变生产配置。
