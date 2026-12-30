# W4-B3③-B10 · 真实来源与首次接入边界

2026-12-29 PT，承看板 397 #8059、小舒 `63e2246`。**只读核验完成，生产仍 HOLD。** 本次问题是旧版要求保留的消息能力缺少运行时发现文件。无需修复 CLI、补写凭据或新开端口。文件消失的历史原因未知。没有试发、启动 Web、登录、接触真实对话或操作设备。

## 1. Freehand：发现文件不是开关

### 本机观测（20:19–20:23，UTC−08:00）

- 旧服务 `68600eb` 同一进程；实际 `server/{config,freehand_sessions,parent_workspace}.py` 与该提交逐字节相符。服务的发送开关已开，不等于本次获准发送。服务和诊断进程指向同一默认 Freehand 根目录，当前用户所有、0700。只查元数据：`sessions/` 存在，`web.json` 的 `lstat` 返回 **ENOENT**，不是拒绝访问。不能推断历史可读、登录有效或账号失效。
- shell 的 `freehand` 与服务配置的 CLI 文件相同：uv 安装 **0.1.5**。当前终端的祖先进程是 Smooth `20261229T032724Z-36a534a2d7` 的 `cli/launch.py`，包版本 **0.2.0**。同 UID 可见 4 个 Smooth 终端进程，包含不同发布目录；不按 `current` 指针给所有进程定版。CLI 问答和家长端向已有会话发消息是两条路径，前者无需发现 Web。
- 可见的同 UID 标准启动形式中，前台 `web` 和 `web --daemon` 均为 0；无名称含 Freehand 的运行中用户服务。只说明采样时**未观察到**标准 Web 进程，不排除其他用户、命名空间、自定义宿主或采样间变化。未扫描端口或请求 HTTP。没有可供旧版 `_daemon()` 发现的入口；不能由此断言守护进程曾崩溃或自动超时。

复核：执行 `python3 -IB scripts/release_admission.py`（不加 `--loopback`），仅在退出 2 且基线稳定时看 `inventory.freehand_history`、`freehand_submit` 和 `incompatibilities`。B10 对发现文件另外要求直属目录 0700、非链接文件 0600、两者同当前 UID、文件单硬链接；检查不打开文件，不证明所有祖先路径、内容、构建或活性。`missing`、`inaccessible`、`review_link`、`review_permissions` 不等价；`present` 也不代表在线。不要改变权限来让检查通过。

版本与进程须**另核对**：比对入口解释器、实际祖先启动器与相应包的 `__init__.py`；仅在本机按 UID 对 `/proc` 启动参数前段分类，输出计数而非原文，区分 CLI、Web 和 MCP。仅比较目录是否相同，不转存环境。两份安装在各自 `freehand/` 目录按 `sha256sum cli.py daemon.py server.py control.py acp.py | sha256sum` 得到：

- 0.1.5 `608d05b1c4ed551d566d2e7064d979dca844b637dcb4a6d702b7d12a6b3949a7`
- 0.2.0 `0f2f98937d1a1b82b3d9de2825b5cf3b508731a1e87b878aae818c1114e0c165`

这是五个文件的定位指纹，不是完整发布签名或在线服务 build ID。以下为**已安装源码**支持的路径，不是运行成功记录或对外稳定 API 承诺。

### 生命周期与提交方式

1. `cli.py:cmd_web`：前台 Web（含 `--json`）自行监听回环，打印含秘密的地址，不负责发布 `web.json`。桌面用的 `web --background` 会调用 `daemon.ensure`：同构建复用，旧构建忙时保留，闲时可能关闭替换，无响应时可能启动。**不是诊断命令**。0.2.0 的 `runtime/auth.py:home` 还可能创建或收紧目录；不通过导入调用它定位文件。
2. `daemon.py:serve` 用动态回环端口，向 Freehand 根写临时文件，刷新后原子替换 `web.json` 并设 0600。内含带秘密的地址、服务令牌、PID、版本、构建与启动时间，不能复制到 Web、日志或工单。默认空闲阈值 600 秒，可覆盖；0.2.0 `server.py:Hub.idle_for` 考虑任务、监听页面和工作台终端。正常退出时核对当前文件 PID 属于自身才删除；异常退出可能残留。0.2.0 `do_GET` 连 ping 都会更新活动时间，本次未调用。
3. 原生交互终端和 Web UI 可发起轮次。旧小舒 `server/freehand_sessions.py:send` 复用原生 Web 的 `POST /api/sessions/{sid}/message`，锁定回环、无代理或重定向，显式 `mode=queue`（原生默认 `steer`）。`control.py:Controller.send` 在**该控制器**忙时排队，空闲可能立即启动线程，别的终端持锁可能拒绝。不得向开发会话试探、插队或降级为 steer。
4. 两版还提供 CLI `-p`（标准输入、JSON 事件、可续接）和 ACP stdio（`session/new`、`session/load`、`session/prompt`）。0.2.0 `cli.py:run_print` 支持续接前缀匹配，`ui.py:run_headless` 有 `result.status`；ACP 加载校验目录，忙时可拒绝，按请求返回 `stopReason`。它们会执行任务，可能读写历史、使用账号或调用工具；不是已有 Web 队列的查询或自动替代品。旧问答凭据桥 `server/freehand_auth.py` 也不是单会话授权。
5. `server.py:allowed/do_POST` 的写请求需要服务级 Bearer。0.2.0 `Hub.ticket_allows` 限定部分 GET（含事件、文件和图片），不能 POST，且这些读取本身也可能泄露内容。**在核查的两版未找到仅限某成员、项目、会话、单次消息的原生写票据**。CLI/ACP 可以不把私人凭据交给调用者，但进程仍持有环境权限，不能当作最小授权边界。

## 2. 五类来源能证明什么

| 来源及证据级别 | 最少可用事实 | 缺失、冲突或越权时 |
|---|---|---|
| Linux AB：本机 MCP + `638d652b` 源码 | `agent_presence_list` 限 `project=xiaoshu-companion`、60 秒、最多 5 条，本次返回 0。`sessions` 有 cwd、开始和结束；`agent_presence` 有节点、项目、可选 cwd、心跳。 | 仅为该短名和时间窗的结果，不是无人工作。未读会话库；没有证实某个会话、计划和结果属于同一次任务。 |
| Freehand：本机元数据 + 两版源码 | 消息响应只有 `result=queued/started`；0.2.0 有队列变化、出队 `user.queue_id`、`turn_end.status` 等内部事件。 | 未实际接收或执行。响应未提供可与操作、执行代次绑定的队列号；路由或凭据变化可退回排队项。不能按时间、相同文本、空闲或最新回复认领结果。 |
| Windows：AB `44641c79` 的 `apps/windows-node/W4B2-ACCEPTANCE.md` 历史验收 | 已有受限前台观察器；曾读 CPU、内存、系统盘、运行时间和 GPU。按配对、主机、接收端启动代次、0–60 秒时效核对 `resources_v1`。 | 旧试验绑定已退役；今天的在线、资源及执行能力未知。过期、撤销或错代隐藏数值，不回退 SSH。观察器不是通用执行器，不重装、不重新配对。 |
| 小舒家长端：旧版源码 + B9 隔离测试 | 高级管理员令牌、成员锁、节点权限、角色工具；发送另有桌面权限和限时确认。候选 `server/parent_operations.py` 按会话及精确操作查演练回执，读前后复查。 | 成员选择、同 UID 或关注均非真人在场证明。未确认撤权不能声称远端已撤；清空并拒绝。`latest` 不能证明指定操作，B9 回执仅 `simulated / not_sent`。 |
| 家庭设备代理：部署元数据 + 源码 | HA 隧道单元 active，映射配置未指定；`deploy/ha_proxy.py` 只允许清单内单实体 GET。路由器状态可独立读，原确认式重启是另一个权限。 | 隧道、健康响应、接收命令均不证明实体状态或控制成功。未探测实体；若未来允许固定操作，须用独立授权的后置读数核对目标、时效和预期，缺证据则未知。 |

**关联边界。** AB `crates/bridge/src/pet_presence.rs` 的在场 ID 可由节点、项目、角色及标签生成，不保证等于 `sessions.id`。旧 `server/parent_workspace.py` 分别查询会话、计划和心跳；候选 `scripts/task_broker.py:tasks` 只按精确 cwd 分别投影会话与心跳，明确不返回全局计划。`crates/store/src/sqlite.rs` 中 `plans` 无权威项目键；严格模式可按步骤合同、修订和 `completion_evidence.outcome_id` 核对 `agent_task_outcomes`，要求 achieved、verified、非空证据、有效方法及 `harness_verified`。这不提供会话归属；普通 `done` 和自报都不是独立结果。

## 3. 最小接入决策（未启用）

- **先读一个事实。** 复用既有本机 AB 查询和家长授权检查；只在可信侧核对精确项目、节点、时效和授权代次，向家长给出有限窗口的观测时间与结论。`agent_presence_list` 的 `compact` 仍可能返回标识、描述和 URL（`crates/bridge/src/mcp_tools.rs:project_agent_presence_rows`），不能把响应透传。短名过滤本身不足；若不能在获准范围内过滤，停止。`scripts/presence_view.py` 仅对应登记的 Windows AB 节点，不拿它冒充 Linux 项目查询。无需新端口、安装、后台采样或写入心跳。
- **真实写入仍关闭准入。** 不把模拟套接字、账本或 `simulate` 权限升级为真实通道。未来若需向已有会话投递，先核实受信本机端能独立限制成员、目的、项目、精确目标、有效期及单次消费；服务秘密不得穿过隔离边界。没有这种约束，不转发通用 Web、CLI 或 ACP。完整 HOME、会话库、日志、SSH 代理和个人凭据都不挂给候选 Web。
- **证据分级。** 只有来源可验证且精确绑定操作、目标、执行代次时才报告对应阶段。接收与排队、执行与退出分别展示；正常退出仍待独立后置核验。超时、断链、乱序、错代、缺关联均保持未知，禁止重发或用另一笔覆盖。核验不符与未核验分开。只保留必要类别和时效，不持久化消息、原始事件或秘密。
- **不动生产。** 保留原服务、发布目录、配置、确认式重启和消息路径。试验结束即撤销临时授权，停止试验端，不改线上路由。正式切换前须另行批准停写、一致备份、旧代码读新数据及恢复演练；优先退代码保留新增写入，快照恢复不是无损回退。见[恢复要求](RELEASE_RECOVERY.md)。

## 4. 唯一下一步：单独确认一次只读验收

建议问句：「这台 Linux 节点上的指定项目，最近一分钟有 AB 心跳吗？」**待确认，尚未执行家长端验收。** 需先指定一位已解锁家长、一个已核实的节点和精确项目、一次前台查询的有效窗口，以及允许独立核对的来源。只看心跳时间，不查任务正文、计划或历史，不启动任务、不发消息、不连 Windows 或设备。没有独立授权或不能限制范围则不开始。

通过条件：同一窗口内由受信操作员对照源端时戳，家长端只显示相符的新鲜观测；无匹配、未来时间、过期或来源不可用时不宣称离线或完成；重锁后不再展示。AB 在场声明是自报，建议刷新间隔可达 120 秒，60 秒仅是本次观察窗口。无有效样本只验到降级，正向仍待证；不为制造样本主动发心跳。该验收不授权任何后续提交、控制、部署或调度。
