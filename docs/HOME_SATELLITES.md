# Wave 3C：全屋智能中枢（HA MCP 策略代理）与多端卫星接力

- **所属阶段**：小舒愿景升级 Wave 3 第二批 · `3C`（`feat/w3c-home-satellites`）
- **隔离边界**：本批次采用 **Module-First, Wire-Later**，仅新增独立模块、隔离单测与本文档，未修改 `server/app.py`、`server/home_gateway.py`、`server/router.py` 或 `web/*`，由单一集成闸门 `W3B2-INT` 统一接线。

---

## 1. 模块一：`server/ha_mcp_adapter.py`（局域网 HA `/api/mcp` 策略代理）

### 1.1 安全不变式（Fail-Closed）
1. **纯局域网传输硬边界**：
   - `validate_lan_ha_url(url)` 仅允许 `http/https` + 私有/回环/链路本地 IP（RFC1918、`127.0.0.0/8`、`::1`、`fc00::/7`、`169.254.0.0/16`、`fe80::/10`）、`localhost` 或 `.local/.lan/.home.arpa/.internal` 主机名；拒绝公网 IP、CGNAT `100.64.0.0/10`、`0.0.0.0`、公网域名及 URL 内嵌凭据。
   - 底层 `httpx.AsyncClient` 强制设置 `trust_env=False`（忽略系统 `HTTP_PROXY`/`HTTPS_PROXY`）与 `follow_redirects=False`（硬拦截 3xx 重定向，防止局域网跳板至公网）。
2. **双门禁确定性分级**：
   - 所有 HA MCP 工具调用均先经 `map_mcp_tool_to_action(tool_name, entity_id)` 映射并交由 `server.home_gateway.classify_action_tier` 判定级别，且结合显式实体白名单（`allowed_entities` / `XIAOSHU_HA_ALLOWED_ENTITIES`）与域安全表校验：
     - **L0（只读）**：`tools/list`、`GetLiveContext`、`HassGetState`、`HassGetWeather` 等允许放行；若指定了 `entity_id`，该实体必须在白名单中且不属于高危域。
     - **L1（可逆护栏控制）**：`HassTurnOn`/`HassTurnOff`/`HassLightSet`/`HassSetVolume` 等仅在安全域（`light`/`scene`/`fan`/`media_player`）+ 白名单实体 + `home_l1_enabled=True` 时执行，并在返回结果与 `undo_log` 中记录可撤销元数据（如 `light_on -> light_off`）。
     - **L2 或未登记动作/实体/高危域**：`lock`/`alarm_control_panel`/`cover`/`switch`/`climate`/`script` 等高危域及任何未知工具一律 fail-closed 硬拦截（**零底层 HTTP 请求发出**），生成 `ParentProposal` 并记录在 `pending_proposals`。
3. **无感优雅降级**：
   - HA 未配置、非局域网 URL、连接拒绝、超时、鉴权失败或 JSON-RPC 错误均返回结构化降级结果（`degraded=True, reason=...`），绝不抛出未捕获异常，不影响本地语音主链路与 Onkyo 功放。

### 1.2 核心导出接口
- `validate_lan_ha_url(url: str) -> tuple[bool, str]`
- `map_mcp_tool_to_action(tool_name: str, entity_id: str = "") -> tuple[str, str]`
- `HomeAssistantMcpAdapter(base_url=None, token_env="XIAOSHU_HA_TOKEN", allowed_entities=None, timeout_s=3.0, transport=None, clock=None)`
  - `await get_status() -> HaMcpStatus`
  - `await list_tools() -> tuple[bool, list[HaMcpToolInfo], str, str]`
  - `await call_tool(tool_name, arguments=None, entity_id="", actor="unknown", home_l1_enabled=False) -> GatewayActionResult`

---

## 2. 模块二：`server/satellite_hub.py`（多端卫星注册、单点发声租约与家庭广播）

### 2.1 对齐 AB 语义与 PAL 机制
- **卫星注册表**：维护 `SatelliteRecord`（`body_id`、`kind ∈ {pad, phone, desktop, esp32_box}`、`room`、`trust_tier ∈ {public_living_room, member_terminal}`、`idle_screensaver`、`online`、`dnd`、`bound_member_id`）。
- **单点发声租约（`SpeechLease`，对齐 AB `embodiment_lease`）**：
  - 同一 `room` 或同一 `member_id` 并发触发时，仅允许持租约的发起终端 `body_id` 发声，防止客厅多台平板/手机/小盒抢答与回声。
  - 支持 TTL 自动过期（可注入 `clock` 做确定性单测）、同端续租与显式释放。
  - `route_reply(...)` 严格校验租约归属，将私聊回复单点锁定回 `(initiating_body_id,)`，绝不跨设备串发。
- **家长授权全屋广播（`HouseholdBroadcast`，对齐 AB `event_spine`）**：
  - 支持受限类别：`meal_ready` / `doorbell` / `timer_reminder` / `family_notice` / `emergency_alert`。
  - 强制要求 `parent_authorized=True` 且 `contains_personal_memory=False`。
  - 自动过滤离线与 DND/静默房间（仅 `emergency_alert` + `override_dnd=True` 可穿透免打扰），并为处于闲置相框屏保（`idle_screensaver=True`）的平板下发 `wake_screensaver=True` 唤醒指令。
  - 每次注册、租约变更、隔离拦截与全屋广播均写入带 SHA-256 哈希链的本地 `event_spine`（`verify_event_spine()` 可独立验真）。
- **公共房间硬隔离（T0 公开域锁死）**：
  - `esp32_box` 无论注册参数如何，强制降级并锁定为 `trust_tier="public_living_room"`、`bound_member_id=None`、`memory_domain="T0_public"`。
  - `allowed_memory_scopes_for_satellite(...)` 对 `esp32_box` 与 `public_living_room` 永远返回 `[]`。
  - `check_satellite_isolation(...)` / `route_reply(...)` / `sanitize_payload_for_satellite(...)` 对任何个人记忆、个人历史、`family:*` 成员域或 L2 控制执行硬拦截或剥离。

---

## 3. 给 `W3B2-INT` 的接线建议

1. **`server/home_gateway.py`**：
   - 在 `HomeControlGateway.__init__` 中增加可选 `ha_mcp: HomeAssistantMcpAdapter | None = None`（配置 `XIAOSHU_HA_URL` + `XIAOSHU_HA_ALLOWED_ENTITIES` 时自动初始化），在 `list_devices_l0()` 合并 `await self.ha_mcp.get_status()`，在 `dispatch()` 新增 `adapter == "home_assistant_mcp"` 分支，将 `home_l1_enabled` 透传给 `self.ha_mcp.call_tool(...)`。
2. **`server/app.py`**：
   - 在 `RUNTIME` 初始化 `SatelliteHub()`；WebSocket `/ws/companion` 握手时按客户端声明的 `body_id / kind / room / trust_tier` 调用 `register_satellite()`，每轮语音进入前调用 `acquire_speech_lease()`，回复下发前经 `route_reply()` 与 `allowed_memory_scopes_for_satellite()` 校验，轮次结束后 `release_speech_lease()`。
   - 新增家长鉴权 API `POST /api/satellites/broadcast` 调用 `RUNTIME.satellite_hub.broadcast(..., parent_authorized=True)`，按返回的 `deliveries` 列表向对应在线 WS 连接推送播报与屏保唤醒事件。
3. **环境变量（按需开启，默认零影响）**：
   - `XIAOSHU_HA_URL`（如 `http://192.168.1.50:8123`）
   - `XIAOSHU_HA_TOKEN`（HA 长期访问令牌）
   - `XIAOSHU_HA_ALLOWED_ENTITIES`（逗号分隔显式白名单，如 `sensor.living_room_temp,light.living_room`）
