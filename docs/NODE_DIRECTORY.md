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

键是固定身份，可选子集。`host` 仅为显示标签（英文字母、数字、连字符，最多 48 字符）；`addresses` 为最多八个 RFC1918 IPv4 地址，仅用于展示和搜索。同一身份地址去重，跨身份冲突、未知字段、重复键、软链接、宽权限或文件大于 4096 字节均拒绝整份档案，不影响原设备目录。首次启用或取消变量需重启应用；之后原子替换私有文件即可，重新读取生效。未设置时不采集节点信息。

## 工作站与独立管理口

`local` 和 `windows` 可各自登记一个 `management_ip`，须为独立的 RFC1918 IPv4 地址，不可与任何主机路径或其他管理口重合。仅用于家长目录显示和搜索，不是系统地址，应用不会向它发送请求或凭据。管理口可访问不表示操作系统在线。接入硬件读数前要通过可信渠道核验证书并使用专用只读账户，不把密码放进档案。

仅 `windows` 可配置 `ab_node`，该值与 AB 的 `agent_presence.node` 区分大小写精确匹配，不从 IP、主机名或任务标题推断。另将 `XIAOSHU_PRESENCE_DB` 指向经确认的本机 AB 运行库绝对路径。不要改动其他功能的数据库配置。未配置或源异常时不创建或回退到旧库。

除目录权限外，还须具有 `allow_node_tasks` 和 `parent_node_tasks` 权限才读取心跳。只查询最新的 Unix 秒时间戳，0 至 60 秒为有效，超过 60 秒为过期，未来时间为异常。该时间只代表一次 AB 记录，不是主机身份认证、开机证明或任务进度；目录中的检查时间是本次读取时间。若没有匹配记录，检查节点是否向同一库上报以及标识是否一致，不要绑定其他节点的会话。

## 证据范围

- `local` 是运行小舒的主机。读取 Linux CPU 短时占用、可用内存、应用所在盘、运行时间及支持 DRM 计数器的显卡；缺项不补零。AB 和当前模型复用现有健康检查，可达不等于任务成功。
- `automation` 对应本机既有的 [HA 只读隧道](HA_PROXY.md)。仅向固定回环代理请求鉴权 `/healthz`，不使用登记地址、环境代理或重定向。映射数不是在线设备数，不能推断整机或 HA 服务状态。时间指本次检查时间，不是最近在线时间。
- `windows` 没有受信心跳前为未知，`laptop` 和 `iphone6s` 为预登记。不会自动绑定在线浏览器，不扫描、唤醒或执行任务。普通语音和公共设备接口不包含这些档案。

验证：`bash scripts/verify_memory.sh tests/test_workstation_status.py tests/test_node_directory.py tests/test_device_directory.py`，以及配置好 Playwright 后执行 `node tests/test_broadcast_loopback.cjs`。线上仅检查版本、匿名拒绝、回环健康和私有档案投影；家长正向交互使用隔离测试家庭或由家长在已解锁终端验收。
