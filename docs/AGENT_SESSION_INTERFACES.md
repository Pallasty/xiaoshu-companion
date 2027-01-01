# 工作伙伴 · Codex、Cursor 会话接口选择

B48 资料核实（2027-01-01 PT）。问题分三类：**看进展、接着聊、对执行中的一轮追加要求**。后两者都可能触发工具调用和真实写入，不能当作状态刷新。此文是接口评估，不是功能已接入的声明。

| 目标 | 如何查看 | 如何续接 | 正在执行时 |
|---|---|---|---|
| Codex App Server | `thread/list`、`thread/loaded/list`、`thread/read`；按需分页 `thread/turns/list` | `thread/resume` 后 `turn/start` | `turn/steer` 必须匹配 `threadId` 和 `expectedTurnId` |
| 本地 Cursor Agent CLI / ACP | 已认证 ACP `session/list`；`session/load` 可重放历史，不能当纯状态读 | CLI `--resume <chatId>` 或 ACP 在本客户端加载会话后 `session/prompt` | 本机版本的 ACP `handlePrompt` 先请求取消已有提示，不能当无损追加；没有核实任意 IDE 窗口接管接口 |
| Cursor Cloud Agents | `GET /v1/agents`、`GET /v1/agents/{id}`、`GET /v1/agents/{id}/runs/{runId}`；单轮或跨轮 SSE | `POST /v1/agents/{id}/runs`，使用原会话和工作区；普通追加遇到活动轮次可能返回 `409 agent_busy` | 同一路径传 `prompt` 和 `delivery: "steer"`，接口可能转为下一轮 |

## 容易误判的地方

- Codex：本机 CLI 0.180.0 在空主目录、断网空间导出的协议确认上述方法。`thread/read` 即使不含轮次，线程对象仍可能有 `preview`、路径等；只在独立代理内筛选授权的线程，向手机仅投影允许字段。`thread/loaded/list` 是该服务实例加载的集合，不代表全机。能恢复磁盘历史不等于连接了另一个终端当前执行的那一轮。`turn/steer` 无活动轮次或轮次不匹配会失败，不能擅自改用 `turn/start`。提交被接收不等于执行完成。
- Cursor 本地：CLI 2026.12.15-99da7c2 的离线帮助与已安装 ACP 实现声明 `loadSession` 及会话列表支持；`session/prompt` 要求当前 ACP 服务持有会话，`session/cancel` 是取消。`persist list/attach/stop` 管理可重连终端，不能据此假设有任意 IDE 对话的注入 API。已有 CLI 运行器也不能自动证明任务归属。
- Cursor 云端：官方 `/v1` 文档将普通 follow-up 和 steer 区分。HTTP 202 `steered` 表示该轮接受，仍可能在下一个安全处理点之前结束而转入下一轮；`queued` 是下一轮排队，不是当前轮已采用。不能保证只作用于指定运行。事件流可能包含消息与工具内容，不能直接转发给家庭端。云端账户、项目和计费边界独立，不因为安装了本地 Cursor 就默认允许上传项目。

## 小舒的接入顺序

先做 Codex 用户明确选定线程的进度投影，再评估本地 Cursor ACP 在小舒实际持有的会话中的状态回报。复用本机独立核准和手机查看窗口，不枚举全家历史，不以路径、进程、最新活动推断成员。真要追加指令时，分别显示目标、是否会中断、是否可能排到下一轮；确认后才能发送，结果未知不重试。云端另需本人选择，不默认启用。

## 依据与边界

- [OpenAI Codex App Server](https://developers.openai.com/codex/app-server/)；本机 `codex app-server generate-json-schema` 的 `ClientRequest` 和 `v2` 参数类型。
- [Cursor Cloud Agents API](https://cursor.com/docs/cloud-agent/api/endpoints) 的 Send a follow-up or steer 与 Stream A Run；[Cursor CLI ACP](https://cursor.com/docs/cli/acp)；[ACP 会话协议](https://agentclientprotocol.com/protocol/session-setup)。本地结论以安装版本的帮助、能力声明和处理逻辑为准，不能把协议可选方法视为客户端已实现。
- 只核对公开文档和软件协议/源码；没有登录云账户、列出或加载私人会话、提交提示、实际中断或发起推理，未验证真实账户、运行中的 IDE、同一服务地址或跨进程互通。

## B49 · Codex 单线程进度（升级候选，非正式接入）

家长问“Codex 那项工作怎么样了？”，再问“需要我确认吗？”或“做完了吗？”。小舒只看已选项。问的是另一种工具时不改选，也不打开原任务。等待确认和等待补充信息可同时存在；手机只提示回电脑处理，不能批准、回复或发指令。短问沿用同一终端、相邻问题 120 秒规则，不能延长分享。

| App Server 报告 | 小舒如何回答 |
|---|---|
| `active` | 运行中；按 `waitingOnApproval` 和 `waitingOnUserInput` 分别提示确认、回复或两者 |
| `idle` | 会话空闲，不说明工作是否完成 |
| `notLoaded` | 这个服务没有加载该线程，其他实例上的情况未知 |
| `systemError` | 服务报告错误，不能判定任务结果 |
| 不认识的状态、请求错配、超时 | 本次不可查，不换线程、不自动重试、不返回旧状态 |

**集成约定**：由持有已初始化 App Server 连接的可信本机控制端明确给出获准成员、项目和一个 UUIDv7 线程。`scripts.codex_progress.CodexBroker(root, member=…, project=…, thread_id=…, rpc=…)` 只接受独立暂存根（仅有空 `view` 目录）。`rpc(request, timeout=1.0)` 必须固定在该连接，按请求编号分发响应、执行超时，并在连接更换时关闭本次代理；它不是从浏览器传来的地址。电脑控制端通过私有管道向原生助手提供 `Choice(本地标签, 项目, broker.alias)`，使用 `reference=None, current=False`。代理用 `scripts.task_broker.listen(broker, root, progress_window=True)`，网页只挂载只读视图，网页根元素可显式设置 `data-desktop-pair="codex"`，不依赖 Freehand 页面或交接脚本。沿用 B48 电脑核对、本人明确选择、手机独立登录和再次核对。一次只配一种来源，不能用任务别名获得普通 Freehand 权限。

电脑确认选项、读取选中项、开启手机窗口与每次进度查询各自按需调用 `thread/read`，固定 `includeTurns: false`。只处理匹配编号、线程和项目、轮次为空的响应；`cwd` 只核对范围，不证明归属。返回的 `preview` 可能含正文，不能记录或转发。进度仅返回状态枚举和 `updatedAt` 秒值；时间变晚是线程有更新，不等于产生新成果。没有轮次、测试、验收或部署证据。这里未提供真实连接或访问真实 Codex 线程；没有枚举、恢复、注入或启动模型。Cursor 仍为 B48 的协议评估。
