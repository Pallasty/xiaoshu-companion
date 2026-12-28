# P4-B · 家庭公开广播与终端回执

这是 [卫星接力](HOME_SATELLITES.md) 中的公开广播路径，不转交私人对话、授权、模型任务或单轮 TTS 租约。仅适合家人自愿加入的可信局域网；设备名和房间标识不是身份验证。不要广播隐私信息，不能把此功能用作可靠的紧急告警。

## 使用与判断

1. 终端进入「控制与偏好 → 日常 → 本机家庭广播」。默认只显示文字；可选本机中文语音或免打扰。该设置按浏览器保存，重新连接时随 hello 登记，不影响正常的一对一回复。默认房间为 `living_room` 或 `study`，可通过页面 `?room=...` 设置，在日常设置中核对。
2. 家长解锁高级配置，输入房间标识与最多 240 字公开通知。留空发往全屋在线终端（可能包括发送端）。核对目标与内容后确认一次。面板显示本次广播的各类回执计数，不把网络投递当作播放成功。
3. 前台网页显示文字，只有终端主动选择朗读、没有录音和其他播放、且浏览器提供本机中文语音时才朗读。不会改用外部语音合成服务。关闭通知、切换成员、启动对话音频、切到后台、断线等会停止当前广播。网页没有设备唤醒权限，不保证后台或锁屏设备能收到提示。

## 协议

- 高级授权 `POST /api/household/broadcast` 继续支持已有类别。`target_rooms`、`target_body_ids` 不指定表示不过滤；显式空集合、无效类型或空白目标会拒绝而不会扩大发送范围。只有 `emergency_alert` 且 `override_dnd: true` 才能穿透广播免打扰。普通网页发送的是 `family_notice`。`delivered_ws_body_ids` 只代表写入 WebSocket 成功。
- 网页通过 `hello.broadcast_muted` 和 `broadcast_preferences.muted` 更新接收偏好；收到 `household_broadcast` 后以 `broadcast_receipt` 返回原 `broadcast_id` 和 `status`，不回传正文。原设备与原连接必须同时匹配。页面对最近 256 个 ID 去重；每次新 POST 都是新通知，结果不明不要重提。
- 高级授权 `GET /api/household/broadcast/{broadcast_id}` 返回设备回执。`pending` 等待中，`displayed` 表示终端报告已显示文字，`played` 表示本机语音报告自然结束，`aborted` 已中止，`muted` 已静音，`unknown` 无法确认。均非人已听到或读到的证据。跳过的终端见初始响应 `skipped_body_ids`。旧版终端没有回执时不推断成功。
- 最近 256 次的回执保存在单进程内存里，不保存正文；45 秒超时、失联、连接替换、发送失败均不重播；已确认终态不能被迟到回执覆盖。进程重启或超出保留范围会返回 404。Freehand 家长 MCP 的提案流程不在本次改动范围。

## 隔离复验

`bash scripts/verify_memory.sh tests/test_broadcast_delivery.py`；安装 Playwright 和 Chrome 后运行 `node tests/test_broadcast_browser.cjs`（模拟音频事件）及 `node tests/test_broadcast_loopback.cjs`（临时数据库、回环服务、两个 Chrome 上下文）。不要在真实家庭终端自动发送验收消息。后续经许可用两台物理终端验证浏览器语音可用性、打断、免打扰和实际听感；换端继续同一任务是独立的下一项。
