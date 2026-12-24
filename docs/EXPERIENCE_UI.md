# 绘本台 / 创意工坊 / 成长时间轴与 DuFlex 静默卡（W3A）

本说明对应 Wave 3 工作流 **3A**（分支 `feat/w3a-experience-ui`）。交付独立可挂载前端模块与纯函数输出策略，**不改** `server/app.py`、现有 `web/app.js` / `web/index.html` / `web/styles.css`。由后续 `W3-INT` 挂入现有 PWA。

## 1. 模块清单

| 文件 | 职责 |
|---|---|
| `server/duflex_policy.py` | 纯函数 `choose_output_mode(...)` 与时间轴/绘本展示辅助；无 I/O、无数据库 |
| `web/experience-ui.js` | 独立模块，导出 `mountExperienceUI(root, { getAdvancedToken, getMemberId })` |
| `web/experience-ui.css` | 体验台样式；消费现有语义色板变量 |
| `tests/test_duflex_policy.py` | DuFlex 分流、403/空时间轴/降级绘本、创意白名单拒绝 |

## 2. DuFlex 输出模式

`choose_output_mode(scene, *, role, game_context=False, homework=False, user_override=None)` 返回：

- `speak_and_card`：卡片 + 语音
- `silent_card_only`：只出卡片，不自动播报
- `stay_silent`：保持安静

默认分流：

- 游戏伴随、作业看图 → `silent_card_only`
- 儿童学习卡壳 → 先卡片、后短语音（`presentation_steps` 为 `("card", "short_speech")`，模式仍为 `speak_and_card`）
- 公开闲聊 → `speak_and_card`
- 夜间/安静场景 → `stay_silent`

任何模式都不得借静默卡绕过儿童护栏或个人锁。`private_content_allowed(...)` 在个人未解锁或儿童护栏未通过时一律拒绝私人内容。`user_override` 只能改展示模式，不能改授权。

## 3. 前端挂载契约

```js
const studio = mountExperienceUI(root, {
  getAdvancedToken: () => advancedUnlockToken,
  getMemberId: () => activeMemberId,
  role: "parent",
  scene: "public_chat",
  gameContext: false,
  homework: false,
});
```

家长解锁后可打开三个页签：

1. **多角色绘本台**：`POST /api/household/story/direct`，按 segment 展示角色 / 声线 / 文本，支持逐段朗读开关。`story-reader` 缺失时展示降级说明，仍继续阅读。
2. **创意工坊**：只提交白名单四动作 `import_copy` / `crop` / `deshadow_brighten` / `export_growth_card`，其余动作前端直接拒绝。
3. **成长时间轴**：`GET /api/household/members/{member_id}/growth_timeline`，只读展示 `category` / `topic` / `status` / 时间，丢弃 `content` 与生物特征字段。

未解锁或接口 **403** 时给出明确提示，清空时间轴列表，不展示其他成员记录。游戏/作业场景按 DuFlex 默认只出卡片、关闭自动逐段朗读。

请求头使用现有家长解锁约定：`X-Advanced-Token`。

## 4. W3-INT 接线建议

1. 在家长抽屉挂载点加载 `/static/experience-ui.css` 与 `/static/experience-ui.js`。
2. 解锁成功后调用 `mountExperienceUI`，把现有 `advancedUnlockToken` 与 `activeMemberId` 传入 getter。
3. 游戏伴随 / 作业看图时调用返回值的 `setScene({ gameContext: true })` 或 `setScene({ homework: true })`。
4. 监听 `xiaoshu:experience-speak`，接到现有 TTS；静默卡模式下不要自动播报。
5. 现有接口有两处与实现对不齐，本赛道按边界不改 `server/app.py` / `bitemporal_memory.py`，体验台按失败关闭处理（不展示私人数据）：
   - `POST /api/household/story/direct` 读取 `plan.note`，而 `StoryPlan` 字段是 `degrade_reason`；
   - `GET /api/household/members/{member_id}/growth_timeline` 调用 `growth_timeline(..., limit=)`，而当前方法签名不接受 `limit`。
   集成时应先修好这两处，再把体验台挂进家长抽屉。体验台已同时接受 `note` 与 `degrade_reason`，并在 403/失败时清空时间轴。

## 5. 验证

```bash
scripts/verify_memory.sh tests/test_duflex_policy.py
```

隔离回归不得触碰正式家庭库，也不得重启现网服务。
