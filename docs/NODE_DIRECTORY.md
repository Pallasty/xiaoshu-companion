# P4-C6 · 家庭节点档案与工作站心跳

在「配置 → 高级 → 家庭设备」解锁后，点「读取目录」取完整快照，或点「仅刷新节点」只查看节点。后者请求 `GET /api/parent/device-directory?scope=nodes`，不调用网关、家电或 HA 实体 API。两种模式都要求有效高级家长授权、成员未锁定和 `home_status` 权限；完成采样后再检查一次。结果不缓存，重新锁定时清除。只在主动读取时采样，不在后台轮询。

## 私有配置

在服务用户所有的 0700 私有目录创建 0600 普通 JSON 文件，设置小舒服务环境变量 `XIAOSHU_NODE_REGISTRY` 为绝对路径。不要将真实主机名、地址、密钥或服务环境文件放入 Git。示例仅用合成数据：

```json
{
  "local": {"host":"demo-local", "management_ip":"192.168.2.17"},
  "windows": {"host":"demo-win", "ab_node":"demo-win", "management_ip":"192.168.2.18", "addresses":["10.1.2.3", "192.168.2.3"]},
  "automation": {"host":"demo-ha"},
  "laptop": {},
  "iphone6s": {}
}
```

键是固定身份，可选子集。未启用采集时 `host` 仅为显示标签（英文字母、数字、连字符，最多 48 字符）；`addresses` 为最多八个 RFC1918 IPv4 地址，仅用于展示和搜索。同一身份地址去重，跨身份冲突、未知字段、重复键、软链接、宽权限或文件大于 4096 字节均拒绝整份档案，不影响原设备目录。首次启用或取消变量需重启应用；之后原子替换私有文件即可，重新读取生效。未设置时不采集节点信息。

## 工作站与独立管理口

`local` 和 `windows` 可各自登记一个 `management_ip`，须为独立的 RFC1918 IPv4 地址，不可与任何主机路径或其他管理口重合。仅用于家长目录显示和搜索，不是系统地址，应用不会向它发送请求或凭据。管理口可访问不表示操作系统在线。接入硬件读数前要通过可信渠道核验证书并使用专用只读账户，不把密码放进档案。

仅 `windows` 可配置 `ab_node`，该值与 AB 的 `agent_presence.node` 区分大小写精确匹配，不从 IP、主机名或任务标题推断。另将 `XIAOSHU_PRESENCE_DB` 指向经确认的本机 AB 运行库绝对路径。不要改动其他功能的数据库配置。未配置或源异常时不创建或回退到旧库。

除目录权限外，还须具有 `allow_node_tasks` 和 `parent_node_tasks` 权限才读取心跳。只查询最新的 Unix 秒时间戳，0 至 60 秒为有效，超过 60 秒为过期，未来时间为异常。该时间只代表一次 AB 记录，不是主机身份认证、开机证明或任务进度；目录中的检查时间是本次读取时间。若没有匹配记录，检查节点是否向同一库上报以及标识是否一致，不要绑定其他节点的会话。

## Windows 身份快照（可选，操作员单次采集）

仅在已授权、已配对的 Linux 采集端使用。私有档案中的 `windows.host` 必须同时是已配置的 SSH 别名和预期 Windows 计算机名（忽略大小写），`ab_node` 必须显式指定。先独立核对并固定 SSH 主机密钥，配置非交互只读权限；不能为通过核验而接受未知密钥。脚本不根据登记地址轮询，也不访问管理口。

从仓库根目录使用应用 Python 环境执行，示例路径需换成实际私有路径：

```sh
export XIAOSHU_NODE_REGISTRY="$HOME/.xiaoshu-ha/nodes.json"
export XIAOSHU_WINDOWS_SNAPSHOT="$HOME/.xiaoshu-ha/windows-snapshot.json"
python -m scripts.windows_snapshot
```

采集端与服务应以同一用户使用相同的两个绝对路径；目录归该用户且权限 0700，档案与快照 0600，不使用符号链接。快照文件名固定，保留同目录的 `windows-snapshot.lock`。信任边界是本机账户和受信 SSH 配置，不允许 Web 客户端上传快照。服务未设置快照变量时沿用原行为。家长目录只在具备心跳读取权限时读取快照，刷新不会发起 SSH。

采集取得互斥锁后，连接前先原子写入未确认记录；仅接受 Windows 平台、匹配主机名和布尔进程结果。退出码 0 为核验成功，1 为本次未确认（含超时），2 为配置、锁或输出不可用（可能未更新文件）。自采集开始 0–60 秒内有效，刷新时超过 60 秒、未来时间、绑定错配、失败或文件异常均不显示已核实。超时不能判为关机。

验收时分别检查主机身份、同名 AB 进程是否可见、AB 会话自然上报的节点标签与数据库，以及过期后的目录降级。快照中的 `node` 来自档案，只用于防止串用，并非远端返回的真实标签。进程存在不证明会话心跳、系统健康、管理口状态或任务归属；不要为验收写入模拟心跳。

### Windows 资源采集与 AB 接入边界

上述单次命令会从同一受信检出读取 `scripts/windows_observation.ps1`，用 Windows PowerShell 非交互执行固定只读查询，不传入用户命令。采集端必须与 `scripts/windows_snapshot.py` 一并保留该文件；不要从可被他人修改的目录执行。SSH 连接超时 5 秒，整次子进程限时 16 秒。只返回计算机名、同名进程是否可见和数字指标，不回传 CIM 原始对象、进程明细、用户名或命令行。无远端安装、轮询、开机服务或新监听端口。

可选字段 `resources_v1` 允许以下子集。旧身份快照仍可读。缺失指标省略，0 是真实读数，不能用 0 代替未知。采集与目录读取都检查字段白名单、严格整数、范围、容量关系和 GPU 编号去重。解析失败不展示旧读数；重新读取时沿用身份的 60 秒时效，重锁后清空目录。

| 字段 | 语义 |
| --- | --- |
| `cpu_pct` | 各处理器 CIM LoadPercentage 的平均百分比，不是长期平均 |
| `memory_mib` | 操作系统可用、可见物理内存，单位 MiB |
| `disk_mib` | 当前账户可用、总系统盘容量，单位 MiB，不汇总其他卷 |
| `uptime_s` | 从 Windows 报告的上次启动时间计算的秒数 |
| `gpus` | 至多八项 `[编号, 利用率百分比, 空闲显存 MiB, 总显存 MiB]`，只采样标准安装位置的 NVIDIA 工具可完整报告的设备 |

这是 Windows 主机采集器，不是 Agent Bridge 守护进程。无需先安装 AB。`ab_node` 用于本地档案绑定，不通过 SSH 写入 `agent_presence`。Windows 上未安装 AB 时，无匹配会话是正常结果。采集器与未来运行时的边界、验收及回滚见 [Windows 接入规划](WINDOWS_AB_PLAN.md)。

## 证据范围

- `local` 是运行小舒的主机。读取 Linux CPU 短时占用、可用内存、应用所在盘、运行时间及支持 DRM 计数器的显卡；缺项不补零。AB 和当前模型复用现有健康检查，可达不等于任务成功。
- `automation` 对应本机既有的 [HA 只读隧道](HA_PROXY.md)。仅向固定回环代理请求鉴权 `/healthz`，不使用登记地址、环境代理或重定向。映射数不是在线设备数，不能推断整机或 HA 服务状态。时间指本次检查时间，不是最近在线时间。
- `windows` 无有效系统快照时系统状态未知，`laptop` 和 `iphone6s` 为预登记。不会自动绑定在线浏览器，不扫描、唤醒或执行任务。普通语音和公共设备接口不包含这些档案。

验证：`bash scripts/verify_memory.sh tests/test_windows_snapshot.py tests/test_workstation_status.py tests/test_node_directory.py tests/test_device_directory.py`，以及配置好 Playwright 后执行 `node tests/test_broadcast_loopback.cjs`。线上仅检查版本、匿名拒绝、回环健康和私有档案投影；家长正向交互使用隔离测试家庭或由家长在已解锁终端验收。

## W3 · 已配对的 Windows 原生节点（可选）

与 Agent Bridge `apps/windows-node/pairing.py` 配套。仅使用同一 Linux 主机、同一服务用户的本地私有文件；不通过 Web 登录或控制工作站。在受信 SSH 别名和主机公钥已独立核验后，由操作员显式配对。目录侧使用两个参数：

- `XIAOSHU_WINDOWS_NODE`：配对目录下 `windows-node.json` 的绝对路径。父目录归当前用户且模式 0700，文件为用户私有普通文件，不使用软链接。
- `XIAOSHU_WINDOWS_BINDING`：该次配对返回的 32 位小写十六进制代次编号。`windows.host` 必须匹配 Windows 计算机名；更换身份或重新配对需重新确认编号，不自动跟随文件切换。

只要任一参数存在就进入 W3，配置残缺、未确认、过期、撤销或文件异常时不回退旧 SSH 快照。`ab_node` 此时只控制独立的会话查询，未配置时显示「AB 会话未绑定」，不是节点注册前置条件。仍需高级家长授权、未锁定、`home_status` 和原节点读取权限；向家长返回前再读一次 W3 状态并复核权限。目录不返回原始配对编号、指纹、启动标识或路径。

同一启动周期内按 Linux `CLOCK_BOOTTIME` 判断（包括休眠）：0 至 60 秒显示上一次「Windows 节点已响应」与资源；未来、跨启动或过期不展示数值。按需刷新才重读；已经显示的页面不会推送更新。前台采集退出后仍可能在时效内，不表示进程常驻，更不是系统在线、AB 会话或任务完成。撤销后下次读取隐藏资源；撤销不删除 SSH 配对。回滚应先在 AB 侧撤销并让家长重锁，再经批准移除两个变量及不再使用的旧快照配置，按发布流程重载服务。

隔离验证：`bash scripts/verify_memory.sh tests/test_windows_node.py`。另用 `XIAOSHU_TEST_W3=1 node tests/test_broadcast_loopback.cjs` 检查合成家庭在五档窗口下的有效、过期、撤销和重锁状态；不设置该变量仍验证旧快照路径。
