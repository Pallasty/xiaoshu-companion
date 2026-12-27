# 「用代码击败神经网络」对小舒的启发及负面对照

一手来源：Jiayi Weng，《[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/#zh)》（2026-12-24）、[原始项目和复现材料](https://github.com/Trinkle23897/beating-neural-nets)、早期《[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)》。这是作者的工程报告。核读原文和仓库、对公开汇总 CSV 逐项计数，没有重训视觉模型、运行外部程序或复赛。

**启发式学习说的是迭代方式，而不是一套通吃的分类算法。** 编程 Agent 在开发期分析反馈、改程序、复验；交付的策略可以不需要模型推理。没有梯度下降不代表没有拟合，也不代表开发、存储和运行成本为零。

|证据|作者的具体做法与限制|
|---|---|
|[Atari 57](https://github.com/Trinkle23897/beating-neural-nets/blob/main/results/atari57.csv)|逐游戏策略。按 `heuristic_noop_mean` 和 `agent57_mean` 复算 **19 高、1 平、37 低**。开局、预处理等有差异。文中 53/2/2 比的是作者早期策略最高分，不是 Agent57。|
|[MuJoCo 11](https://github.com/Trinkle23897/beating-neural-nets/blob/main/results/mujoco11.csv)|同 256 个起点对选定 Minari 检查点，按两列均值复算 **7 高、1 平、3 低**。不是所有任务胜出，不是显著性检验。5 月 HalfCheetah 用在线规划，12 月版本去掉额外模拟器。|
|[ImageNet](https://github.com/Trinkle23897/beating-neural-nets/tree/main/imagenet)|才是 Fisher + ridge：多尺度颜色、边缘、局部模式差异，239,072 维特征，分类后还用相关类复查重排。作者报告 Top-1 66.0%，高于 AlexNet 56.5%，低于 ResNet-18 69.8%；H200 单张 P95 为 20.77 ms，未比 AlexNet 的 17.38 ms 更快。作者另测的四项视觉任务均落后于 CNN。|
|[19 路围棋](https://github.com/Trinkle23897/beating-neural-nets/blob/main/results/go.csv)|保留搜索和自弈，使用棋形、统计表与决策树，非 Fisher。核对 `6.3 Astra / held_out / 300`：Pachi 500 为 384/512，GNU Go 10 为 279/512，KataGo S65M **仅 1 visit** 为 64/512。开发时已知这些对手的胜率，测试是新对局而非未知对手；不能推成击败顶级棋力。|

## 小舒文本迁移：特征与分类器分别对照

[协议](PROTOCOL.md) · [程序](../../scripts/benchmark_xdm_fisher.py) · [轻量结果](fisher.json) · [原生逐题配对](qwen4.json)

这不是原视觉算法的复现。只用冻结训练行：C1+ 144 条训练、72 条带标注留出（包括改写），C2+ 64/48。训练集的字符 1/2-gram TF-IDF 不变，均衡 softmax 必须逐题复现 R1。另一种表示从标点分隔的五字符局部窗提取 TF-IDF，以固定随机符号投影到 32 维，训练集上拟合 8 分量对角高斯混合。按 [改进 Fisher 向量](https://www.vlfeat.org/api/fisher-fundamentals.html) 聚合归一化一、二阶残差，带符号平方根再 L2，得 512 维。无已知词项时为零；空输入或并列弃权。两种表示分别用均衡 softmax 和带类别逆频率权重的多输出 ridge（λ=1、无偏置、解样本空间线性方程）。固定随机种子，未按留出成绩重调超参。

|文本表示与分类器|任务 /72|难度 /72|工具 /48|私密→公开 /12|误动作 /42|漏动作 /6|
|---|---:|---:|---:|---:|---:|---:|
|R1 字符 TF-IDF + softmax|56|59|33|1|3|4|
|相同 TF-IDF + ridge|60|61|34|1|1|4|
|局部 Fisher + softmax|25|30|20|0|8|4|
|局部 Fisher + ridge|29|34|16|1|8|4|
|Qwen16 参考（D2A / C2+）|61|64|46|0|0|1|

**只换 ridge 值得独立复验，不建议把这套文本 Fisher 作为新默认。** 当前文本窗口短，随机投影、混合分量、局部聚合都可能影响结果，不能把差距唯一归因于 Fisher 本身，更不能外推到视觉和音频。这里没有测轻量模型的冷启动、部署时延或实际云端收益。

### 补充分析：相差一题不代表错在同一题

看到总分后加做的描述性分析，使用 D2C 封存指纹一致的首组输出，仅比较各自带标注留出。最后一列是「都错」的子集。

|TF-IDF ridge 对 Qwen16|都对|仅 ridge 对|仅 Qwen 对|都错|都错且答案相同|
|---|---:|---:|---:|---:|---:|
|任务|51|9|10|2|1|
|难度|59|2|5|6|5|
|工具|33|1|13|1|1|

若把“两者一致”当作正确保证，仍会放过共同错误。事后知道哪边正确并不是可部署的选择器。尤其难度与工具，错误可能相关；两者同时执行也省不掉前段开销。

**下轮建议**：把历史错误变成按主题隔离的开发回归样例，不把本批留出当新证据。另建校准集和不可见的独立主题终测，比较固定规则、R1、ridge、Qwen16 与“仅低风险任务先用 ridge、低置信再交 Qwen”的离线候选。用训练外数据校准分数间隔，分别报告覆盖率、已接纳错误、调用 Qwen 比例、端到端 P95、隐私和动作错误；不以模型分数授予权限。不要把任务或难度标签当成实际模型收益标签。任何规则改动须经代码审查、回归、可回滚版本和宿主授权，不能让线上 Agent 据单次反馈自行改写权限策略。
