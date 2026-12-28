# C5-1 · 安桥客厅功放只读核验

目的：区分网络可达、控制协议有回包、主区电源得到确认这三件事。不新增控制动作、后台轮询或 HA 映射，不以 Cast 发现状态推断功放电源。

- 同一台 PR-RZ5100 由既有 eISCP 客户端查询。UDP `ECN` 只计设备发现；TCP 建连也只计可达。`tcp_status` 区分 `not_checked`、`connect_error`、`io_error`、`timeout`、`closed`、`incomplete`、`responding`，最后一项仅表示有完整协议帧。
- 只有主区 `PWR00` / `PWR01` 分别确认待机 / 开机。无确认回包的音区 `power` 是 `unknown`。其他区电源、音量、Cast 可用性和上一次结果都不能代替本次主区回包。`cinema_active` 只表示确认主区开机，不是独立的待机证据。
- 网页家长面板显示分区电源；设备目录及「客厅功放现在是什么状态？」共用主区摘要。仅主区开机且字段有效时补充音量、静音和已知输入名；设备发现与 TCP 无响应不矛盾。未确认电源时不执行相对音量增减。

## 现场与复验

2026-12-28 PT：用户手机端报告待机。实机 UDP 返回对应型号，TCP 可建立连接，但单独的主区电源只读查询在 2.5 秒内未返回状态，单 CR 对照亦无状态。不能据此认定实际电源、设备故障、协议不支持或开机时行为。没有发送开机、音量或信源控制指令。

复验：在自然开机时，对照手机 App 的主区电源、当前输入、音量与静音，用现有 `/api/home/onkyo?refresh=true` 作一次只读采样，再核对浏览器及设备目录。仅比较已确认字段；状态不明不触发重试或开机。不要把完整响应中的网络标识写入项目记录。若开机仍无回包，再核对设备端网络控制设置和连接占用；没有开机证据不延长待机探测链。

隔离命令：`bash scripts/verify_memory.sh tests/test_onkyo_evidence.py tests/test_device_directory.py`，`node tests/test_broadcast_loopback.cjs`（Playwright + Chrome）。合成帧及浏览器模拟不能替代开机实机验证。
