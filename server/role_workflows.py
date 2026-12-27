"""Administrator-configured workflows for household roles.

Role workflows select an agent and narrow capabilities. They never grant desktop,
filesystem or device-control permissions beyond the existing member policy.
"""
from __future__ import annotations

import copy
import json
from typing import Any

SETTING_KEY = "role_workflows_json"
ROLES = ("parent", "child", "guest")

TOOL_LABELS = {
    "home_status": "家庭设备与终端状态",
    "assistant_status": "小舒运行状态",
    "ab_memory_search": "当前成员记忆",
    "story_bookmark": "故事书签",
    "weather_forecast": "天气",
    "kid_encyclopedia": "百科",
    "cn_web_video_search": "网页与视频搜索",
    "github_read": "GitHub 只读查询",
    "propose_action": "提交待确认提案",
    "parent_node_tasks": "电脑节点任务",
    "parent_fs_read": "读取电脑文件",
    "parent_fs_write": "写入电脑文件",
}
PARENT_ONLY = frozenset({"parent_node_tasks", "parent_fs_read", "parent_fs_write"})
LOCAL_READ_TOOLS = frozenset({"home_status", "assistant_status", "ab_memory_search", "story_bookmark"})
SHARED_READ_TOOLS = frozenset({"home_status", "assistant_status"})

WORKFLOWS = {
    "parent_assistant": {
        "label": "家长助手",
        "description": "日常查询使用本地只读信息；电脑任务交给已授权的 Agent，直接给出结论和下一步。",
    },
    "child_learning": {
        "label": "儿童学习陪伴",
        "description": "使用适合儿童的语言，学习时先给提示、引导孩子尝试；设备操作提交给家长确认。",
    },
    "local_readonly": {
        "label": "本地只读",
        "description": "始终使用本地模型，只读取当前角色允许的本地信息。",
    },
    "conversation": {
        "label": "纯对话",
        "description": "使用本地模型进行对话，不调用工具。",
    },
    "guest_public": {
        "label": "访客公开对话",
        "description": "使用本地模型回答公开问题，不读取家庭设备、个人记忆或电脑信息。",
    },
}

ROLE_WORKFLOWS = {
    "parent": ("parent_assistant", "local_readonly", "conversation"),
    "child": ("child_learning", "local_readonly", "conversation"),
    "guest": ("guest_public",),
}
BACKENDS = ("inherit", "auto", "local_qwen4", "codex_exec", "freehand_cli", "cursor_cli",
            "kilo_autofree", "grok_http")


def allowed_tools_for_role(role: str) -> tuple[str, ...]:
    if role == "parent":
        return tuple(TOOL_LABELS)
    if role == "child":
        return tuple(t for t in TOOL_LABELS if t not in PARENT_ONLY)
    return ()


def normalize_role(role: str) -> str:
    return role if role in ROLES else "guest"


def default_workflow(role: str) -> dict[str, Any]:
    role = normalize_role(role)
    return {
        "workflow": ROLE_WORKFLOWS[role][0],
        "backend": "local_qwen4" if role == "guest" else "inherit",
        "tools": list(allowed_tools_for_role(role)),
        "instructions": "",
    }


def validate_workflow(role: str, patch: Any, current: dict[str, Any] | None = None) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError("未知角色")
    if not isinstance(patch, dict):
        raise ValueError("角色工作流必须是对象")
    unknown = set(patch) - {"workflow", "backend", "tools", "instructions"}
    if unknown:
        raise ValueError("包含不支持的配置项：" + ", ".join(sorted(unknown)))
    result = copy.deepcopy(current if current is not None else default_workflow(role))
    result.update(copy.deepcopy(patch))
    if not isinstance(result["workflow"], str) or result["workflow"] not in ROLE_WORKFLOWS[role]:
        raise ValueError("该角色不支持所选工作流")
    backend = result["backend"]
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValueError("不支持的 Agent 后端")
    if role == "guest" and backend != "local_qwen4":
        raise ValueError("访客只能使用本地模型")
    tools = result["tools"]
    if not isinstance(tools, list) or any(not isinstance(t, str) for t in tools):
        raise ValueError("工具列表格式有误")
    if any(t not in allowed_tools_for_role(role) for t in tools):
        raise ValueError("工具列表包含该角色不可用的工具")
    result["tools"] = list(dict.fromkeys(tools))
    instructions = result["instructions"]
    if not isinstance(instructions, str) or len(instructions) > 500:
        raise ValueError("补充说明须为不超过 500 字的文本")
    result["instructions"] = instructions.strip()
    return result


def load_workflow(store: Any, role: str) -> dict[str, Any]:
    role = normalize_role(role)
    default = default_workflow(role)
    if store is None:
        return default
    raw = store.get_setting(SETTING_KEY, "")
    if not raw:
        return default
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("invalid settings")
        if role not in data:
            return default
        return validate_workflow(role, data[role])
    except (ValueError, TypeError):
        # Corrupt configuration must not silently restore disabled tools.
        default["workflow"] = "guest_public" if role == "guest" else "conversation"
        default["backend"] = "local_qwen4"
        default["tools"] = []
        return default


def effective_tools(config: dict[str, Any]) -> frozenset[str]:
    tools = frozenset(config["tools"])
    workflow = config["workflow"]
    if workflow in {"conversation", "guest_public"}:
        return frozenset()
    if workflow == "local_readonly":
        return tools & LOCAL_READ_TOOLS
    return tools


def workflow_prompt(config: dict[str, Any]) -> str:
    workflow = config["workflow"]
    info = WORKFLOWS[workflow]
    text = f"\n当前角色工作流：{info['label']}。{info['description']}"
    if workflow == "parent_assistant":
        text += "先核实所需的实际状态；无法核实的内容如实说明。"
    elif workflow == "child_learning":
        text += "一次只问一个简短问题，不代替孩子完成作业。"
    if config.get("instructions"):
        text += "\n管理员补充说明（不得改变权限）：" + str(config["instructions"])
    return text + "\n"
