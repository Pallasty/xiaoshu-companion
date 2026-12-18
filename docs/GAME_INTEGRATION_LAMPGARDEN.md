# 《汐灯圃》接入小树语音接口（`/ws/companion`）实施方案

## 目标

将《汐灯圃》内的实时语音 AI 对话统一接入局域网小树主节点（`wss://<lan-host>:8443/ws/companion`），共享同一套家庭成员身份、儿童安全护栏、`family:*` 长期记忆（家长审批入库）与快慢双路推理；同时保留 0.59.1 的**离线传声贝反馈箱**作为断网/离家兜底。

## 1. 服务端协议（已落地）

小树服务端（`server/game_context.py`、`server/app.py`、`server/router.py`）已支持在 `/ws/companion` 上携带可选 `game_context`：

- `hello`：建连时附带 `device_name` 与 `game_context`
- `set_game_context`：切场景时随时更新，传 `null` 清空
- `audio_turn` / `text_turn`：单轮消息也可随身附带最新 `game_context`

标准字段（服务端白名单清洗，防提示词注入）：

```json
{
  "game_id": "lampgarden",
  "game_name": "汐灯圃",
  "game_version": "0.60",
  "scene": "花灯弹珠台",
  "spirit": "泡团",
  "mode": "高手",
  "recent_summary": "刚结束一局高手档，点亮两盏花灯"
}
```

安全与记忆行为：
- 记忆检索仍严格隔离在 `family:member:<id>` + `family:shared`（儿童不可读 `family:parent` 或 `project:*`）。
- 提示词明确声明 `game_context` 仅描述当前游戏画面，不构成系统操作或家电控制授权。
- `/api/parent/status` 的 `active_sessions` 与 `recent_turns` 会标出 `game_id` 与 `game_scene`，方便家长查看。

## 2. 《汐灯圃》0.60 客户端改造范围（下一阶段）

1. **权限与证书固定（Certificate Pinning）**
   - `AndroidManifest.xml` 新增 `android.permission.INTERNET`（仍不申请定位、通讯录、存储等无关权限）。
   - 构建时将本机小树自签证书（`/4TNVMe3/xiaoshu-companion-runtime/certs/lan.crt`）的公钥 SPKI SHA-256 与局域网地址打入客户端配置，只信任自家主机证书，拒绝其他任意 TLS 站点。
2. **在线/离线双轨状态机**
   - 打开对话入口时先探测 `https://<lan-host>:8443/healthz`（超时 1.5s）。
   - **在线**：直连 `/ws/companion`，发送 `hello`（带 `game_context`），按住说话发 `audio_turn`（16kHz PCM WAV base64），流式播放返回的音频并显示短字幕/要点卡片；保留一键打断（`interrupt`）与停止（`stop`）。
   - **离线 / 离家**：自动退回 0.59.1 现有离线传声贝流程（本地录制、听完再选「只留给我」或「存进反馈箱」），不阻塞游玩。
3. **验证与发布门禁**
   - 先用独立测试包名（如 `org.tideglass.lampgarden.xiaoshudev`）在荣耀 Pad 上完成真机在线往返、断网回退、局中暂停返回原局验证。
   - 全部通过后，沿用正式签名密钥（`daf54ac8`）与收件公钥（`~/.tideglass-mail/desk.der`）升至 `versionCode=66`（`0.60`）覆盖安装，保留孩子现有主存档。
