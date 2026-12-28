# R4-D3D1｜离线成对质量评测

这里验证的是**裁判能否区分正确、错误和缺测**。没有运行模型，`results.json` 不是 Qwen 或其他后端的准确率。没有把 D3C 的模拟耗时或本轮对照答案当作采集数据，也不涉及权限或调度变更。

## 自检

在仓库根目录（项目 Python 环境）运行：

```bash
python -B -m scripts.benchmark_xdm_r4d3d1 | cmp - benchmarks/xdm_r4d3d1/results.json
bash scripts/verify_memory.sh tests/test_xdm_r4d3d1.py
```

按[协议](PROTOCOL.md)，五个房间分别属于 fit、calibration、development、evaluation、stress，最后一组含负温度、空集合和条件写入提案。每组各有算术、结构、提取、条件、偏序、工具、引用、任务图八题。数字边界用十进制比较；图只接收节点、边、终点，复用 C3C3 的宿主契约及静态验证，不确认、不执行。引用仅检查给定题面里的来源和值，不证明外部事实。

40 道题每题放置四组正反例，160 对自检覆盖四格各 40 对；1/2 ms 是占位值。程序对每一档核对预期标签，不按总体数量抵消。`results.json` 记录每组题面摘要、上游裁判和协议版本。只有五个场景且题型模板复用，不能用这些样例拟合或估计跨任务收益。自检样例已公开，不能再宣称是未见的盲测集。

## 采集接口（不含采集器）

```bash
python -B -m scripts.benchmark_xdm_r4d3d1 --prompts development > prompts.jsonl
python -B -m scripts.benchmark_xdm_r4d3d1 --replay development --backend local-v1 < observations.jsonl
```

导出每行含 `task_id`（题面 UTF-8 的 SHA-256）和 `prompt`。**只将 prompt 给模型**。外部记录器应固定同一后端版本、提示模板和解码配置，隔离上下文，平衡先后顺序；用唯一后端配置标识区分不同实验。不在此脚本中读取登录信息、访问网络或加载权重。

每组必须完整提交 16 行 JSONL，顺序不限，示意（题号须替换，耗时仅示意）：

```jsonl
{"task_id":"<摘要>","backend":"local-v1","effort":"off","status":"ok","latency_ms":312,"answer":"[\"A\",\"B\"]"}
{"task_id":"<同一摘要>","backend":"local-v1","effort":"on","status":"timeout","latency_ms":5000,"answer":null}
```

- `ok` 的 `answer` 是原始回答字符串，须能解析成一个 JSON 值（不超过 16384 字符）；格式错误判错。`timeout` / `error` 必须配 `null`。每条记录最多 131072 字符，耗时为正整数毫秒。未知字段、重复键、伪造分区字段、缺档或不匹配的题号/后端拒绝整批。程序检查记录一致性，不认证采集来源。
- 输出不回显回答。`rows` 含每档状态、耗时、标签和原因；合法提取列表另给逐项 TP/FP/FN。仅双完成对进入 `cells` 和 `comparable`，`gain` 是 off 错 on 对，`regression` 相反。`unavailable` 保留在总分母，差值为 null。`delta_quality` 与 `delta_latency_ms` 均为 on 减 off，不做效用加权。
- D3D2 应先扩充未公开、按来源隔离的独立场景并冻结验证规则，再在资源与权限确认后做真实成对采集。不要把此自检的四格比例、时间或分区名称当作训练证据。
