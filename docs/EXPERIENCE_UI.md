# 绘本台 / 创意工坊 / 成长时间轴与 DuFlex 静默卡（W3A）

本说明对应 Wave 3 工作流 **3A**。`W3-INT` 已把体验台挂进家长高级面板：页面加载 `experience-ui.js` / `experience-ui.css`，解锁后才调用 `mountExperienceUI`。游戏伴随与作业看图默认 `silent_card_only`，自动 TTS 关闭，用户仍可显式重播。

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
4. 仅浏览器无本地朗读能力时发出 `xiaoshu:experience-speak`，宿主只监听一次并在解锁期间接入现有 TTS；静默卡模式下不要自动播报。
5. `W3-INT` 已修好两处接口：`story/direct` 同时返回 `note` 与 `degrade_reason`；`growth_timeline` 接受可选 `limit`。未解锁仍返回 403，体验台继续按失败关闭处理。

## 5. 验证

```bash
scripts/verify_memory.sh tests/test_duflex_policy.py
```

隔离回归不得触碰正式家庭库，也不得重启现网服务。
