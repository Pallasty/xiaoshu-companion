# 小舒创意桥接模块（W5：多角色绘本导演 + 离线创意工坊）

本说明对应工作流 **W5**（分支 `feat/w5-story-creative`），为小舒提供两个零耦合、可优雅降级的可选适配器，供 Wave 2 集成闸门（`W-INT`）按需接入主路由与家长面板。

---

## 1. 多角色绘本导演桥接（`server/story_director_bridge.py`）

- **复用来源**：只读对接 `/Data/CascadeProjects/agent-bridge/apps/story-reader` 的 `book_cast_entries` 角色声线档案表（使用 SQLite `file:<path>?mode=ro` 只读 URI，绝不写入或锁死 `story-reader` 状态库）。
- **声线解析优先级**：
  1. 家庭自定义角色声线表（`FamilyCastRegistry`，归属小舒本地运行目录，支持别名与跨篇持久化复用）；
  2. `story-reader` 只读档案匹配（保留 `external_voice_id` 溯源，同时映射为小舒可离线播放的 `AVAILABLE_VOICES`）；
  3. 确定性内置角色声线回退（未配置或库缺失时自动标记 `degraded=True` 与清晰原因，不阻塞讲故事）。
- **核心导出接口**：
  - `StoryDirectorBridge(story_reader_db=..., family_cast=..., base_speed=0.96).direct_story(text, title=..., book_id=...) -> StoryPlan`
  - `StoryPlan.segments`：按旁白 / 对白 / 章节标题拆分的 `StorySegment` 列表，含角色名、声线 ID、语速（限 `[0.85, 1.25]`）与自然停顿毫秒数。

---

## 2. 离线创意工坊桥接（`server/creative_studio_bridge.py`）

- **复用来源**：对齐 `/Data/CascadeProjects/photocraft-agent-tools/agent.py` 的回环认证协议与安全护栏。
- **白名单动作（Fail-Closed）**：仅允许 `import_copy`、`crop`、`deshadow_brighten`、`export_growth_card` 四项儿童安全创意动作，拒绝一切未授权动作。
- **硬安全边界**：
  - 仅允许连接 `127.0.0.1` 回环地址；
  - `confined_path` 强制约束相对路径在工作区目录内，拒绝绝对路径、`..` 穿越、越界符号链接及 `.agent` 内部目录；
  - `require_new` 禁止覆盖已有文件或悬空符号链接；
  - PhotoCraft 协作版在线时强制校验 `document.inspect` 的 `revision` 与 `path`（冲突抛 `RevisionConflictError`）；
  - PhotoCraft 协作版未启动时自动优雅降级为本机 Pillow 离线处理（返回 `backend="local_pillow_fallback"`, `degraded=True`）。
- **核心导出接口**：
  - `CreativeStudioBridge(workspace, host="127.0.0.1").execute(action, **kwargs) -> CreativeActionResult`
