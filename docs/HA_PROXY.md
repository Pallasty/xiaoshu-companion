# P4-C2 · 独立只读代理与 SSH 回环转发

代理和小舒应用分开发布。部署这两个用户服务不需要切换小舒版本，也不表示获准读取任何实体。首次筛选只读 HA 实体、设备、区域注册表的元数据，不用状态 API 列表。不要将真实目录、凭据、地址或服务环境文件提交到 Git。

## 两端安装约定

- HA 主机：`deploy/ha_proxy.py` 安装到 `~/.local/share/xiaoshu-ha/ha_proxy.py`，`deploy/systemd/xiaoshu-ha-proxy.service` 放入用户服务目录。以当前用户建立 `~/.config/xiaoshu-ha/`（0700），`allow.json` 初值 `{}`。代理只监听 `127.0.0.1:18123`，只连接 `127.0.0.1:8123`，不使用网络代理，不追随重定向。不要将此端口映射出主机。
- 小舒主机：`~/.xiaoshu-ha/`（0700，本地 Linux 文件系统，不能放在无法保留权限的共享盘）。`tunnel.env` 仅含 `HA_SSH_TARGET=user@host`，使用经核实的 known_hosts 和已有非交互 SSH 连接。`deploy/systemd/xiaoshu-ha-tunnel.service` 安装于该目录，使用绝对路径 `systemctl --user enable --now`。SSH 仅在本机 `127.0.0.1:18123` 监听；无代理转发、远程命令或自动信任新主机。未改动 SSH 密钥或远端账户已有权限。
- 两端私有目录内的 `client.key` 是同一随机 32 字节的 64 位小写十六进制串（不是 HA 令牌）。在内存中生成，用已验证 SSH 的标准输入传递。不要写入命令行、日志、仓库、聊天或服务单元。凭据和清单均为当前服务用户所有、0600 的普通文件。用户服务需要 linger；启用后检查 `is-active`、`is-enabled` 及回环监听地址。SSH 会自动重连，链路可用性以带客户端鉴权的 GET `/healthz` 为准，返回 `allowed` 为映射数，**不**测试 HA 令牌或读数。

## 首次授权与撤销

1. 没有兼容且获准的候选时保持 `{}`；无需录入 HA 令牌。以后在 HA 完成集成并核对 ID、设备类型、房间与实体显示名。不得把全部实体或服务凭据默认纳入授权。
2. 有明确授权后才在 HA 主机可信交互终端运行 `/usr/bin/python3 -IB ~/.local/share/xiaoshu-ha/ha_proxy.py set-token`。输入专用最小权限用户的 HA 令牌（隐藏输入，不经小舒主机）；保存为 `ha.token`。令牌本身不一定只读，代理才限制请求范围；同一系统用户及主机管理员仍属信任边界。
3. HA 主机按批准清单原子替换 `allow.json`。格式例：`{"light.example":"light","sensor.example":"temperature"}`。仅允许 light、fan 和明确为 temperature/humidity 的 sensor，最多 24 条。逐次复核清单；只允许 GET `/api/states/<精确ID>`，仅返回经过校验的状态及必要单位与类型。无列表、无写入、无令牌回显。无效文件整体拒绝。
4. 按 [小舒映射规范](HA_READONLY.md) 配置小舒，URL `http://127.0.0.1:18123`，`token` 仅使用代理的 `client.key`，实体必须是服务端授权子集。启用需单独安排小舒应用重启。核对真实读数以 HA 页面为准，不能用合成回环测试代替。
5. 紧急撤销时将远端策略换回 `{}`、在 HA 吊销令牌；取消小舒侧映射并重启应用。停用隧道或代理分别用 `systemctl --user disable --now xiaoshu-ha-tunnel.service` 和 `systemctl --user disable --now xiaoshu-ha-proxy.service`。重新启用前检查 SSH 身份和文件权限。不要删除其他服务、账户或 SSH 授权。

## 验收

`bash scripts/verify_memory.sh tests/test_ha_proxy.py tests/test_ha_readonly.py` 使用隔离网络、临时凭据和合成实体。上线空清单只验证鉴权、只读和拒绝路径，不发送真实控制命令。代理认证通过但清单为空时实体请求应返回 403，未认证应返回 401。
