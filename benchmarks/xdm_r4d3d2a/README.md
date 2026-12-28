# R4-D3D2A｜合成题库与 Qwen4 成对采集器

**这是采集准备，不是模型测评。** `results.json` 只记录离线模拟。冻结范围与失败口径见 [PROTOCOL.md](PROTOCOL.md)。不修改生产服务、不训练路由器。

| 分区 | 合成源场景 | 每类题数 | 题目对 | off 先 / on 先 |
|---|---:|---:|---:|---:|
| fit | 24 | 24 | 192 | 96 / 96 |
| calibration | 8 | 8 | 64 | 32 / 32 |
| development | 8 | 8 | 64 | 32 / 32 |
| evaluation | 16 | 16 | 128 | 64 / 64 |
| stress | 8 | 8 | 64 | 32 / 32 |

每个场景八题：算术、结构、集合提取、条件、偏序规划、只读工具提案、证据引用、静态图修复。不同分区使用不同计算规则、图缺陷、冲突条件等。去掉仓名再查重；这不是语义去重。场景、模板组和题面分开，题型、语法与旧图契约仍共享。同场景八题相关，不应视为八个独立来源。生成器及答案公开，不能声称盲测。pilot 是 development 子集，**不增加题数**。

## 默认离线

在仓库根目录使用项目 Python 环境：

```bash
python -B -m scripts.benchmark_xdm_r4d3d2a | cmp - benchmarks/xdm_r4d3d2a/results.json
python -B -m scripts.benchmark_xdm_r4d3d2a --plan pilot
bash scripts/verify_memory.sh tests/test_xdm_r4d3d1.py tests/test_xdm_r4d3d2a.py
```

第一条命令对每题模拟一次 off 错 on 对、一次 off 对 on 错，合计 1024 对、2048 条模拟响应。报告不含模拟耗时或真实模型成绩。第二条只显示计划摘要，**不触发推理**。

## 后续真实先导实验（另行确认设备与权限）

仅在本地 Qwen4 服务已就绪、允许占用设备并核对版本后执行。使用仓库外私有目录下不存在的新文件。将 `BUILD` 设为操作员核实的权重、服务和模板组合版本（1–96 位字母数字或 `_.-`），不要填写凭据。回放使用同一标识和相同代码版本。

```bash
python -B -m scripts.benchmark_xdm_r4d3d2a --collect pilot --allow-local-qwen4 \
  --build "$BUILD" --trace "$TRACE"
python -B -m scripts.benchmark_xdm_r4d3d2a --replay pilot \
  --build "$BUILD" --trace "$TRACE"
```

采集串行发出 16 次请求，文件独占创建（0600），每行刷新。无重试、断点续采或自动扩量。中断后保留旧文件排查，不要直接重试；不完整批次不能评分。构建标识为操作员声明，端点别名、批次与摘要校验不是模型身份认证。只保存完整 JSON 最终回答或错误标记，不存思考块。完整 JSON 可能仍含敏感内容，原始记录不得提交。回放报告不回显答案。

先检查 `outcomes`、`unavailable` 和逐档 token 计数。`final` 仅表示格式可解析，不表示正确；`invalid_json` 判错；`timeout`、`transport`、`response`、`boundary`、`truncated` 不计作答错。`comparable` 是双完成分母，`cells` 是质量变化四格。若出现边界不明、后端不匹配或系统性截断，先查模板、上下文预算与服务日志，不要把剩余样本外推为模型总体表现。非流式接口不提供可靠首 token 时间，off/on 仅表示请求档位。
