"""Host-controlled Cloud Agent loop (Kilo AutoFree + xAI Grok HTTP) with AB op-log writeback.

Security & isolation invariants:
- The cloud model NEVER receives direct MCP access, filesystem access, or L1/L2 execution rights.
- All tools are executed locally by the host with strict whitelists:
  1. `ab_memory_search`: strictly scoped to `allowed_scopes_for(member_id, member_role)`
  2. `github_read`: read-only GitHub API restricted to configured whitelist repos
  3. `home_status`: L0 read-only home device status
  4. `propose_action`: creates a pending parent-confirmation proposal (never executes writes)
- Every tool step and cloud turn is logged to local SQLite (`agent_ops`) and written back to
  Agent-Bridge memory (`companion_op_log`) inside the member's `family:*` scope.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .ab_bridge import FAMILY_SHARED_SCOPE, AgentBridgeAdapter, allowed_scopes_for
from .cn_search import search_cn_knowledge_and_videos
from .config import SETTINGS
from .freehand_auth import resolve_freehand_auth
from .home_gateway import HomeControlGateway
from .household_store import HouseholdStore, memory_scope_for_member, sanitize_agent_policy
from .parent_workspace import parent_fs_read, parent_fs_write, query_node_tasks
from .session_kernel import TurnScope

logger = logging.getLogger("xiaoshu.cloud_agent")

DESKTOP_CLI_BACKENDS = ("codex_exec", "freehand_cli", "cursor_cli")
VALID_CLOUD_BACKENDS = ("auto", "local_qwen4", *DESKTOP_CLI_BACKENDS, "kilo_autofree", "grok_http")
DEFAULT_CODEX_MODELS: tuple[str, ...] = (
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-luna",
)
_CODEX_MODEL_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$")
KILO_CATALOG_TTL_S = 300.0

_kilo_catalog_cache: dict[str, Any] = {"fetched_at": 0.0, "models": {}}


def list_available_codex_models(cache_path: Path | None = None) -> list[str]:
    """Return visible Codex/GPT models from ~/.codex/models_cache.json with safe fallback."""
    path = cache_path or (Path.home() / ".codex" / "models_cache.json")
    found: list[str] = []
    try:
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            entries = raw.get("models", []) if isinstance(raw, dict) else []
            for item in entries:
                if not isinstance(item, dict):
                    continue
                if item.get("visibility") != "list":
                    continue
                slug = str(item.get("slug") or item.get("id") or "").strip()
                if slug and _CODEX_MODEL_SLUG_RE.match(slug) and slug not in found:
                    found.append(slug)
    except Exception:
        pass
    return found or list(DEFAULT_CODEX_MODELS)


def normalize_codex_model(raw: str | None) -> str:
    val = (raw or "").strip()
    if val and _CODEX_MODEL_SLUG_RE.match(val):
        return val
    return SETTINGS.codex_model or "gpt-6.3-astra"


def normalize_cloud_backend(raw: str | None) -> str:
    val = (raw or "").strip().lower()
    if val == "http":
        return "grok_http"
    if val in ("qwen4", "local", "local-qwen4"):
        return "local_qwen4"
    if val in ("freehand", "freehand-cli", "freehand_exec"):
        return "freehand_cli"
    if val in ("cursor", "cursor-agent", "cursor_agent", "cursor-cli"):
        return "cursor_cli"
    if val in VALID_CLOUD_BACKENDS:
        return val
    return "codex_exec"


def resolve_secret_env(var_name: str, machine_env_path: Path | None = None) -> str:
    """Read an API key from process env or lazily from machine.env. Never log its value."""
    name = (var_name or "").strip()
    if not name:
        return ""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = machine_env_path or SETTINGS.machine_env_path
    try:
        if not env_file.is_file():
            return ""
        for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                cleaned = v.strip()
                if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
                    cleaned = cleaned[1:-1]
                return cleaned.strip()
    except Exception:
        return ""
    return ""


def has_secret_env(var_name: str, machine_env_path: Path | None = None) -> bool:
    return bool(resolve_secret_env(var_name, machine_env_path=machine_env_path))


def allowed_github_repos(raw: str | None = None) -> set[str]:
    src = SETTINGS.github_allowed_repos if raw is None else raw
    repos: set[str] = set()
    for part in (src or "").split(","):
        cleaned = part.strip().strip("/")
        if cleaned and "/" in cleaned and len(cleaned.split("/")) == 2:
            repos.add(cleaned)
    return repos


def normalize_freehand_params(params: dict[str, Any]) -> dict[str, Any]:
    """Validate partial updates from the UI and persisted CLI settings."""
    result: dict[str, Any] = {}
    model = params.get("freehand_model")
    if isinstance(model, str) and _CODEX_MODEL_SLUG_RE.fullmatch(model.strip()):
        result["freehand_model"] = model.strip()
    effort = params.get("freehand_effort")
    if effort in ("none", "low", "medium", "high", "xhigh", "max"):
        result["freehand_effort"] = effort
    if "freehand_timeout_s" in params:
        try:
            result["freehand_timeout_s"] = max(15, min(180, int(params["freehand_timeout_s"])))
        except (TypeError, ValueError, OverflowError):
            pass
    return result


def freehand_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "freehand_model": "auto", "freehand_effort": "low", "freehand_timeout_s": 60,
        **normalize_freehand_params(vars(SETTINGS)),
        **normalize_freehand_params(overrides or {}),
    }


def describe_cloud_backends(
    active_codex_model: str | None = None, cli_params: dict[str, Any] | None = None,
    *, public: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return non-secret status metadata for all selectable deep/cloud backends."""
    fh = freehand_params(cli_params)
    freehand_auth = resolve_freehand_auth(SETTINGS.runtime_dir)
    freehand_installed = bool(shutil.which(SETTINGS.freehand_bin))
    codex_ok = Path(SETTINGS.codex_bin).exists()
    cursor_bin_ok = Path(SETTINGS.cursor_cli_bin).exists()
    cursor_key_ok = has_secret_env(SETTINGS.cursor_cli_api_key_env)
    grok_key_ok = has_secret_env(SETTINGS.grok_api_key_env)
    kilo_key_ok = has_secret_env(SETTINGS.kilo_api_key_env)
    codex_models = list_available_codex_models()
    chosen_codex = normalize_codex_model(active_codex_model)
    auto_policy = "2B 建议分档" if SETTINGS.fast_2b_enabled else "主机规则·默认本地"
    local_route = (f"{SETTINGS.fast_llm_model} → " if SETTINGS.fast_2b_enabled else "") + SETTINGS.local_qwen4_model
    return {
        "auto": {
            "id": "auto",
            "label": f"自动分级路由（{auto_policy}）",
            "ready": True,
            "model": f"{local_route} | {SETTINGS.codex_fast_model} | {chosen_codex}",
            "fast_cloud_model": SETTINGS.codex_fast_model,
            "flagship_cloud_model": chosen_codex,
            "note": f"{auto_policy}；主机执行成员权限、隐私、离线和预算约束。影子建议不参与执行。",
        },
        "local_qwen4": {
            "id": "local_qwen4",
            "label": "本地 Qwen4 深脑（L1 主力 · MI50 不出门）",
            "ready": True,
            "model": SETTINGS.local_qwen4_model,
            "endpoint": SETTINGS.local_qwen4_api_url,
            "key_configured": False,
            "note": "默认 L1 本地深脑；主会话不自动回退到云端。",
        },
        "codex_exec": {
            "id": "codex_exec",
            "label": f"Codex Exec / GPT 系列（云端 · {chosen_codex}）",
            "ready": codex_ok,
            "model": chosen_codex,
            "available_models": codex_models,
            "reasoning_effort": SETTINGS.codex_reasoning_effort,
            "isolated_home": str(SETTINGS.codex_isolated_home),
            "note": "支持 GPT 全系列（含 gpt-6.3-astra / gpt-6.2-sol），已隔离 HOME 与全局 skills",
        },
        "freehand_cli": {
            "id": "freehand_cli",
            "label": "Freehand CLI（无头文本问答）",
            "ready": freehand_installed and freehand_auth is not None,
            "installed": freehand_installed,
            **({} if public else {"auth_source": freehand_auth.source if freehand_auth else "missing"}),
            "model": fh["freehand_model"],
            "reasoning_effort": fh["freehand_effort"],
            "timeout_s": fh["freehand_timeout_s"],
            "note": "freehand -p - · 优先复用本机 Freehand 凭据，不挂载桌面 MCP",
        },
        "cursor_cli": {
            "id": "cursor_cli",
            "label": f"Cursor CLI（无头只读 · {SETTINGS.cursor_cli_model}）",
            "ready": cursor_bin_ok,
            "model": SETTINGS.cursor_cli_model,
            "bin": SETTINGS.cursor_cli_bin,
            "key_env": SETTINGS.cursor_cli_api_key_env,
            "key_configured": cursor_key_ok,
            "note": "无头只读模式（-p --mode ask）；需先在终端执行 cursor-agent login 或在 machine.env 配置 CURSOR_API_KEY",
        },
        "kilo_autofree": {
            "id": "kilo_autofree",
            "label": "Kilo AutoFree（免费云模型 + Agent）",
            "ready": True,
            "model": SETTINGS.kilo_model,
            "endpoint": SETTINGS.kilo_api_url,
            "key_configured": kilo_key_ok,
            "note": "官方 Kilo Gateway 免费路由（零费用校验，支持主机侧工具循环）",
        },
        "grok_http": {
            "id": "grok_http",
            "label": "xAI Grok API（备用 · 云端 Agent）",
            "ready": grok_key_ok,
            "model": SETTINGS.grok_model,
            "endpoint": SETTINGS.grok_api_url,
            "key_env": SETTINGS.grok_api_key_env,
            "key_configured": grok_key_ok,
            "note": "已检测到 XAI_API_KEY（未充值前作备用）" if grok_key_ok else "未检测到 XAI_API_KEY",
        },
    }


def _is_zero_price(value: Any) -> bool:
    if value is None or value == "":
        return True
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _model_entry_is_free(entry: dict[str, Any]) -> bool:
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict) or not pricing:
        return False
    checked = 0
    for field_name in ("prompt", "completion", "request", "image", "input_cache_read", "input_cache_write"):
        if field_name in pricing:
            checked += 1
            if not _is_zero_price(pricing[field_name]):
                return False
    return checked > 0


async def verify_kilo_free_model(
    model_id: str,
    *,
    models_url: str = SETTINGS.kilo_models_url,
    client: httpx.AsyncClient | None = None,
    force_refresh: bool = False,
) -> tuple[bool, str]:
    """Verify via public Kilo catalog (no key) that `model_id` exists and has zero cost."""
    now = time.time()
    models_map: dict[str, dict[str, Any]] = _kilo_catalog_cache.get("models", {})
    if force_refresh or not models_map or (now - float(_kilo_catalog_cache.get("fetched_at", 0.0))) > KILO_CATALOG_TTL_S:
        try:
            if client is not None:
                resp = await client.get(models_url, follow_redirects=False)
            else:
                async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as tmp:
                    resp = await tmp.get(models_url)
            resp.raise_for_status()
            payload = resp.json()
            raw_list = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_list, list):
                return False, "Kilo 模型目录格式无效"
            fresh: dict[str, dict[str, Any]] = {}
            for item in raw_list:
                if isinstance(item, dict) and item.get("id"):
                    fresh[str(item["id"])] = item
            _kilo_catalog_cache["fetched_at"] = now
            _kilo_catalog_cache["models"] = fresh
            models_map = fresh
        except Exception as exc:
            return False, f"无法校验 Kilo 免费模型目录：{exc}"

    entry = models_map.get(model_id)
    if not entry:
        return False, f"Kilo 目录中未找到模型 {model_id}"
    if not _model_entry_is_free(entry):
        return False, f"拒绝调用非零费用模型：{model_id}"
    return True, "ok"


READ_ONLY_OBSERVATION_TOOLS = frozenset({
    "ab_memory_search",
    "github_read",
    "home_status",
    "weather_forecast",
    "kid_encyclopedia",
    "cn_web_video_search",
    "parent_fs_read",
    "parent_node_tasks",
})


@dataclass
class AgentOpStep:
    tool_name: str
    args_summary: str
    result_summary: str
    status: str = "ok"
    elapsed_ms: int = 0
    step_quality: str = "valid_tool"  # valid_observation | valid_tool | recovery | redundant_retry | failed
    train_worth: int = 1  # 1 = useful supervised step (decoupled from final turn outcome), 0 = mask out
    recovery_hint: str = ""


def classify_step_and_recovery(
    *,
    tool_name: str,
    args_summary: str,
    result: dict[str, Any],
    status: str,
    prior_steps: list[AgentOpStep],
) -> tuple[str, int, str]:
    """PyRUA + RUA-SFT inspired per-step evidence verification & supervision classification.

    Decouples per-step usefulness (`train_worth` 0/1) from final episode success and
    emits a concise recovery hint to prevent blind retries on identical arguments.
    """
    same_prior = any(
        s.tool_name == tool_name and s.args_summary == args_summary
        for s in prior_steps
    )
    if same_prior:
        return (
            "redundant_retry",
            0,
            "检测到与前一步参数完全相同的重复调用；请勿盲目重试，请调整参数、检查前置证据或直接基于已有证据作答。",
        )

    ok_flag = status == "ok" and result.get("ok") is not False
    # Embodied visual short-loop override: even if exit status is ok, an objective before/after
    # visual verifier failure demotes the step and feeds a grounded recovery hint back to the agent.
    vis_verify = result.get("_visual_verify") if isinstance(result, dict) else None
    if isinstance(vis_verify, dict):
        v_verdict = str(vis_verify.get("verdict") or "")
        v_hint = str(vis_verify.get("recovery_hint") or "").strip()
        if v_verdict in ("error_detected", "no_visual_change", "expectation_missed"):
            return (
                "failed",
                0,
                v_hint or f"视觉前后帧核验未通过（{v_verdict}），请勿原样重试，请调整操作或核对界面状态。",
            )

    if not ok_flag:
        err_text = str(result.get("error") or status or "").strip()
        if status == "rejected" or "白名单" in err_text or "权限" in err_text or "拒绝" in err_text:
            hint = "当前操作超出权限或白名单边界，禁止重试；请直接向用户说明限制或改用允许的只读查询/提案工具。"
        else:
            hint = f"上一步工具未获得有效结果（{err_text[:80] or status}）；如需重试请先修改参数或换一种验证手段，最多补试一次。"
        return "failed", 0, hint

    prev_had_failure = bool(
        prior_steps
        and prior_steps[-1].step_quality in ("failed", "redundant_retry")
    )
    if prev_had_failure:
        return "recovery", 1, ""

    if tool_name in READ_ONLY_OBSERVATION_TOOLS:
        # Empty search result is still a valid observation, just advise broadening or summarizing.
        if result.get("count") == 0 or (isinstance(result.get("links"), list) and len(result["links"]) == 0 and result.get("count") is None):
            return "valid_observation", 1, "本次检索返回空结果；如需再查请更换关键词，否则直接结合常识作答。"
        return "valid_observation", 1, ""

    return "valid_tool", 1, ""


@dataclass
class CloudAgentResult:
    raw_content: str
    reported_model: str = ""
    op_steps: list[AgentOpStep] = field(default_factory=list)
    tool_fallback: bool = False


CLOUD_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ab_memory_search",
            "description": "检索当前家庭成员允许访问的 Agent-Bridge 长期记忆（仅限当前成员私有与家庭共享区，绝不包含开发记忆）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "中文或英文检索关键词"},
                    "limit": {"type": "integer", "description": "返回条数上限（1到5）", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_read",
            "description": "只读查询白名单内的 GitHub 仓库（文件、最近提交、公开 Issue 或仓库信息），严禁写入。",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "仓库名，格式 owner/name，必须在白名单内"},
                    "action": {
                        "type": "string",
                        "enum": ["repo_info", "commits", "issues", "file"],
                        "description": "只读查询动作",
                    },
                    "path": {"type": "string", "description": "当 action=file 时的相对文件路径"},
                    "limit": {"type": "integer", "description": "commits/issues 返回条数（1到5）", "default": 3},
                },
                "required": ["repo", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "home_status",
            "description": "L0 只读查询家庭设备当前状态（如客厅安桥功放与已接入的家居网关状态），不可控制设备。",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather_forecast",
            "description": "只读查询家里所在城市今天或明天的天气（气温范围、天气现象、降水概率）。不能查询其他城市。",
            "parameters": {
                "type": "object",
                "properties": {
                    "when": {"type": "string", "enum": ["today", "tomorrow"], "description": "查询今天还是明天"},
                },
                "required": ["when"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "story_bookmark",
            "description": "读取或保存当前小朋友的睡前故事书签（上次讲到哪一章、主角和情节进度），方便下次接着讲。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["get", "save"], "description": "get 读取上次进度，save 保存当前进度"},
                    "title": {"type": "string", "description": "故事标题（save 时填写）"},
                    "summary": {"type": "string", "description": "讲到哪里的简短摘要（save 时填写，不超过120字）"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kid_encyclopedia",
            "description": "只读查询中文维基百科词条摘要，用于核实科学、自然、动物、天文、字词等知识，回答小朋友时请用通俗口语转述。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "要查询的中文词条名称（如：霸王龙、光合作用、瑞利散射）"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_action",
            "description": "当需要新增家庭成员、修改偏好、写入重要家庭长期记忆或建议家庭设备操作时，提交待家长确认的提案（不会直接执行）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["new_member", "member_pref", "family_memory", "home_action"],
                    },
                    "title": {"type": "string", "description": "简短提案标题"},
                    "reason": {"type": "string", "description": "提出原因"},
                    "payload": {"type": "object", "description": "结构化提案内容"},
                },
                "required": ["kind", "title", "reason"],
            },
        },
    },
]

ASSISTANT_STATUS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "assistant_status",
        "description": "只读查询小舒自身的本地模型、记忆服务和家庭日常模式运行状态。",
        "parameters": {"type": "object", "properties": {}},
    },
}

PARENT_NODE_TASKS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "parent_node_tasks",
        "description": "【仅家长】只读查看电脑端节点（Agent-Bridge）上正在运行的会话、在线代理和最近推进中的计划进度。",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
            },
        },
    },
}

PARENT_FS_READ_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "parent_fs_read",
        "description": "【仅家长】在家长已授权的可读目录白名单内，列出目录或读取文本文件摘要。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "位于可读白名单内的绝对路径"},
                "max_chars": {"type": "integer", "minimum": 200, "maximum": 6000, "default": 3000},
            },
            "required": ["path"],
        },
    },
}

PARENT_FS_WRITE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "parent_fs_write",
        "description": "【仅家长】在家长明确授权的可写目录白名单内，写入或追加 UTF-8 文本文件。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "位于可写白名单内的绝对文件路径"},
                "content": {"type": "string", "description": "要写入的 UTF-8 文本内容"},
                "mode": {"type": "string", "enum": ["overwrite", "append"], "default": "overwrite"},
            },
            "required": ["path", "content"],
        },
    },
}

CN_WEB_VIDEO_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cn_web_video_search",
        "description": "只读检索国内可直连的知识链接与视频（B站/知乎/央视网/百度百科等，自动屏蔽 YouTube/X 等海外不可访问站点），适合推荐阅读链接和视频。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "中文搜索关键词"},
                "include_videos": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
}


_HOME_STATUS_PRIVATE_KEYS = frozenset({
    "host", "hostname", "port", "mac", "mac_address", "broker", "endpoint", "url",
    "base_url", "ip", "ip_address", "address", "token", "access_token", "password",
    "secret", "authorization", "api_key", "credentials", "recent_audit", "audit_log",
    "bound_member_id", "session_id",
})
_HOME_STATUS_PRIVATE_TEXT = re.compile(
    r"(?:https?|mqtts?|wss?)://[^\s，。；、）)]+"
    r"|(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f])"
    r"|(?<![0-9])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?::[0-9]+)?(?![0-9])"
    r"|(?i:bearer)\s+[^\s,;]+",
)


def _redact_home_status(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _redact_home_status(v)
            for k, v in value.items()
            if str(k).lower() not in _HOME_STATUS_PRIVATE_KEYS
            and not str(k).lower().endswith(("_token", "_password", "_secret"))
        }
    if isinstance(value, (list, tuple)):
        return [_redact_home_status(v) for v in value]
    if isinstance(value, str):
        return _HOME_STATUS_PRIVATE_TEXT.sub("[已隐藏]", value)
    return value


class HostToolExecutor:
    """Executes whitelisted cloud-agent tools locally under member & safety constraints."""

    def __init__(
        self,
        *,
        ab: AgentBridgeAdapter | None,
        store: HouseholdStore | None,
        home_gateway: HomeControlGateway | None,
        member_id: str,
        member_role: str,
        onkyo_l1_enabled: bool = False,
        github_repos: set[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        agent_policy: dict[str, Any] | None = None,
        ab_db_path: Path | None = None,
        ai_prefs: dict[str, Any] | None = None,
        turn: TurnScope | None = None,
        owns_turn: Callable[[TurnScope], bool] | None = None,
        allowed_tools: frozenset[str] | None = None,
        local_readonly: bool = False,
        terminals_provider: Callable[[], list[dict[str, Any]]] | None = None,
        assistant_status_provider: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        workflow_policy: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.workflow_policy = workflow_policy
        self.allowed_tools = allowed_tools
        self.local_readonly = local_readonly
        self.terminals_provider = terminals_provider
        self.assistant_status_provider = assistant_status_provider
        self.turn = turn
        self._owns_turn = owns_turn
        self.ab = ab
        self.store = store
        self.home_gateway = home_gateway
        self.member_id = member_id
        self.member_role = member_role
        self.onkyo_l1_enabled = onkyo_l1_enabled
        self.github_repos = github_repos if github_repos is not None else allowed_github_repos()
        self.http_client = http_client
        self.agent_policy = sanitize_agent_policy(agent_policy, role=member_role)
        self.ab_db_path = ab_db_path
        self.ai_prefs = ai_prefs if isinstance(ai_prefs, dict) else {}

    def available_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas visible to this member (least-privilege per role & policy)."""
        tools = list(CLOUD_AGENT_TOOLS)
        if self.ai_prefs.get("web_search_enabled") or self.ai_prefs.get("recommend_links_enabled"):
            tools.append(CN_WEB_VIDEO_SEARCH_TOOL)
        if self.member_role == "parent":
            if self.agent_policy.get("allow_node_tasks"):
                tools.append(PARENT_NODE_TASKS_TOOL)
            if self.agent_policy.get("read_paths"):
                tools.append(PARENT_FS_READ_TOOL)
            if self.agent_policy.get("write_paths"):
                tools.append(PARENT_FS_WRITE_TOOL)
        if self.assistant_status_provider is not None:
            tools.append(ASSISTANT_STATUS_TOOL)
        tools = [t for t in tools if self._restriction(t["function"]["name"]) is None]
        if self.local_readonly or (self.workflow_policy is not None
                                  and self.workflow_policy()["workflow"] == "local_readonly"):
            restricted = []
            for t in tools:
                if t["function"]["name"] == "story_bookmark":
                    t = {
                        "type": "function",
                        "function": {
                            "name": "story_bookmark",
                            "description": "只读获取当前成员的故事书签。",
                            "parameters": {
                                "type": "object",
                                "properties": {"action": {"type": "string", "enum": ["get"]}},
                                "required": ["action"],
                            },
                        },
                    }
                restricted.append(t)
            tools = restricted
        return tools

    def _restriction(self, name: str, args: dict[str, Any] | None = None) -> str | None:
        from .role_workflows import LOCAL_READ_TOOLS, effective_tools
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return "当前角色工作流未开放此工具。"
        readonly = self.local_readonly
        if self.workflow_policy is not None:
            current = self.workflow_policy()
            if name not in effective_tools(current):
                return "当前角色工作流未开放此工具。"
            readonly = readonly or current["workflow"] == "local_readonly"
        if readonly:
            if name not in LOCAL_READ_TOOLS:
                return "本轮仅允许本地只读查询。"
            if name == "story_bookmark" and args is not None and args.get("action") != "get":
                return "本轮只能读取故事书签。"
        return None

    def require_current_turn(self) -> None:
        """Do not let an expired request trigger more tool rounds or fallbacks."""
        turn = self.turn
        if turn is None:
            return
        if not turn.active or turn.member_id != self.member_id:
            raise asyncio.CancelledError
        if self._owns_turn is not None and not self._owns_turn(turn):
            turn.close()
            raise asyncio.CancelledError

    async def execute(
        self, name: str, raw_args: str | dict[str, Any], *, call_id: str = "",
    ) -> tuple[dict[str, Any], AgentOpStep]:
        """Dispatch a model call once per binding, preserving host policy checks."""
        turn = self.turn
        if turn is None:
            return await self._dispatch(name, raw_args)
        self.require_current_turn()
        call_id = call_id.strip()
        if not turn.issue(call_id) or not turn.claim(call_id):
            reason = "工具调用 ID 缺失或已使用，未再次执行。请核对已有结果，不要重试。"
            return {"ok": False, "error": reason}, AgentOpStep(name, "", reason, status="rejected")
        # No suspension between claim and entering the original host dispatcher.
        try:
            outcome = await self._dispatch(name, raw_args)
        except (Exception, asyncio.CancelledError):
            turn.settle(call_id, confirmed=False)
            self.require_current_turn()
            raise
        self.require_current_turn()
        if not turn.settle(call_id, confirmed=True):
            raise asyncio.CancelledError
        return outcome

    async def _dispatch(self, name: str, raw_args: str | dict[str, Any]) -> tuple[dict[str, Any], AgentOpStep]:
        t0 = time.perf_counter()
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                parsed = json.loads(raw_args or "{}")
                args = parsed if isinstance(parsed, dict) else {}
            except Exception:
                args = {}

        args_summary = json.dumps(args, ensure_ascii=False)[:240]
        restriction = self._restriction(name, args)

        if restriction:
            result, status = {"ok": False, "error": restriction}, "rejected"
        elif name == "assistant_status":
            if self.assistant_status_provider is None:
                result, status = {"ok": False, "error": "助手状态查询不可用"}, "error"
            else:
                result, status = await self.assistant_status_provider(), "ok"
        elif name == "ab_memory_search":
            result, status = await self._tool_ab_memory_search(args)
        elif name == "github_read":
            result, status = await self._tool_github_read(args)
        elif name == "home_status":
            result, status = await self._tool_home_status()
        elif name == "propose_action":
            result, status = await self._tool_propose_action(args)
        elif name == "weather_forecast":
            result, status = await self._tool_weather_forecast(args)
        elif name == "story_bookmark":
            result, status = await self._tool_story_bookmark(args)
        elif name == "kid_encyclopedia":
            result, status = await self._tool_kid_encyclopedia(args)
        elif name == "parent_node_tasks":
            result, status = await self._tool_parent_node_tasks(args)
        elif name == "parent_fs_read":
            result, status = await self._tool_parent_fs_read(args)
        elif name == "parent_fs_write":
            result, status = await self._tool_parent_fs_write(args)
        elif name == "cn_web_video_search":
            result, status = await self._tool_cn_web_video_search(args)
        else:
            result = {"ok": False, "error": f"工具未在白名单内：{name}"}
            status = "rejected"

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        res_summary = json.dumps(result, ensure_ascii=False)[:320]
        step = AgentOpStep(
            tool_name=name,
            args_summary=args_summary,
            result_summary=res_summary,
            status=status,
            elapsed_ms=elapsed_ms,
        )
        return result, step

    async def _tool_ab_memory_search(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.ab is None:
            return {"ok": False, "error": "AB 记忆适配器未初始化"}, "error"
        query = str(args.get("query") or "").strip()[:120]
        limit = max(1, min(5, int(args.get("limit") or 4)))
        scopes = allowed_scopes_for(self.member_id, self.member_role)
        items = await self.ab.search_family_memories(query=query, allowed_scopes=scopes, limit=limit)
        return {
            "ok": True,
            "scopes": scopes,
            "count": len(items),
            "items": [{"scope": it.scope, "content": it.content[:240]} for it in items],
        }, "ok"

    async def _tool_github_read(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        repo = str(args.get("repo") or "").strip().strip("/")
        if repo not in self.github_repos:
            return {
                "ok": False,
                "error": f"仓库 {repo} 不在只读白名单内",
                "allowed_repos": sorted(self.github_repos),
            }, "rejected"
        action = str(args.get("action") or "repo_info").strip().lower()
        limit = max(1, min(5, int(args.get("limit") or 3)))
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "xiaoshu-companion-readonly",
        }
        gh_token = resolve_secret_env("GITHUB_TOKEN")
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"

        try:
            if action == "repo_info":
                url = f"https://api.github.com/repos/{repo}"
                data = await self._http_get_json(url, headers)
                return {
                    "ok": True,
                    "repo": repo,
                    "description": str(data.get("description") or "")[:200],
                    "default_branch": data.get("default_branch", ""),
                    "updated_at": data.get("updated_at", ""),
                }, "ok"
            if action == "commits":
                url = f"https://api.github.com/repos/{repo}/commits?per_page={limit}"
                data = await self._http_get_json(url, headers)
                commits = []
                if isinstance(data, list):
                    for c in data[:limit]:
                        msg = str(((c.get("commit") or {}).get("message") or "")).splitlines()[0][:120]
                        commits.append({"sha": str(c.get("sha") or "")[:7], "message": msg})
                return {"ok": True, "repo": repo, "commits": commits}, "ok"
            if action == "issues":
                url = f"https://api.github.com/repos/{repo}/issues?state=open&per_page={limit}"
                data = await self._http_get_json(url, headers)
                issues = []
                if isinstance(data, list):
                    for it in data[:limit]:
                        issues.append(
                            {
                                "number": it.get("number"),
                                "title": str(it.get("title") or "")[:120],
                                "state": it.get("state", ""),
                            }
                        )
                return {"ok": True, "repo": repo, "issues": issues}, "ok"
            if action == "file":
                rel_path = str(args.get("path") or "").strip().lstrip("/")
                if not rel_path or ".." in rel_path:
                    return {"ok": False, "error": "无效文件路径"}, "rejected"
                url = f"https://api.github.com/repos/{repo}/contents/{rel_path}"
                data = await self._http_get_json(url, headers)
                content = ""
                if isinstance(data, dict) and data.get("encoding") == "base64" and data.get("content"):
                    raw_bytes = base64.b64decode(str(data["content"]))
                    content = raw_bytes.decode("utf-8", errors="replace")[:1600]
                return {"ok": True, "repo": repo, "path": rel_path, "content": content}, "ok"
            return {"ok": False, "error": f"不支持的 github_read 动作：{action}"}, "rejected"
        except Exception as exc:
            return {"ok": False, "error": f"GitHub 只读查询失败：{exc}"}, "error"

    async def _http_get_json(self, url: str, headers: dict[str, str]) -> Any:
        if self.http_client is not None:
            resp = await self.http_client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()

    async def _tool_home_status(self) -> tuple[dict[str, Any], str]:
        if self.home_gateway is None:
            return {"ok": False, "error": "家庭网关未初始化"}, "error"
        status = await self.home_gateway.list_devices_l0(onkyo_l1_enabled=self.onkyo_l1_enabled)
        if not isinstance(status, dict):
            return {"ok": False, "error": "家庭网关返回的数据格式无效，暂时无法确认设备状态。"}, "error"
        result: dict[str, Any] = {"ok": True, "tier": "L0", "devices": status}
        if self.local_readonly or (self.workflow_policy is not None
                                  and self.workflow_policy()["workflow"] == "local_readonly"):
            # Daily inventory excludes control audit history and network connection details.
            result["devices"] = _redact_home_status(status)
        if self.terminals_provider is not None:
            result["terminals"] = self.terminals_provider()
        return result, "ok"

    async def _tool_weather_forecast(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        from .weather import fetch_weather_forecast

        when = str(args.get("when") or "today").strip().lower()
        if when not in ("today", "tomorrow"):
            return {"ok": False, "error": "只支持 today 或 tomorrow"}, "rejected"
        city, lat, lon = ("", None, None)
        if self.store is not None:
            city, lat, lon = self.store.get_home_location()
        result = await fetch_weather_forecast(
            when,
            http_client=self.http_client,
            lat=lat,
            lon=lon,
            city_label=city or None,
        )
        return result, ("ok" if result.get("ok") else "error")

    async def _tool_story_bookmark(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.store is None:
            return {"ok": False, "error": "家庭数据库未初始化"}, "error"
        action = str(args.get("action") or "get").strip().lower()
        key = f"story_bookmark:{self.member_id}"
        if action == "get":
            raw = self.store.get_setting(key, "")
            if not raw:
                return {"ok": True, "has_bookmark": False, "message": "还没有保存过故事书签"}, "ok"
            try:
                data = json.loads(raw)
                return {"ok": True, "has_bookmark": True, "bookmark": data}, "ok"
            except Exception:
                return {"ok": True, "has_bookmark": False}, "ok"
        if action == "save":
            title = str(args.get("title") or "").strip()[:48]
            summary = str(args.get("summary") or "").strip()[:160]
            if not title or not summary:
                return {"ok": False, "error": "保存书签需要 title 和 summary"}, "rejected"
            payload = {"title": title, "summary": summary, "updated_at": int(time.time())}
            self.store.set_setting(key, json.dumps(payload, ensure_ascii=False))
            return {"ok": True, "saved": payload}, "ok"
        return {"ok": False, "error": f"不支持的 story_bookmark 动作：{action}"}, "rejected"

    async def _tool_kid_encyclopedia(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        from urllib.parse import quote

        topic = str(args.get("topic") or "").strip()[:60]
        if not topic:
            return {"ok": False, "error": "词条不能为空"}, "rejected"
        url = f"https://zh.wikipedia.org/api/rest_v1/page/summary/{quote(topic)}"
        headers = {"User-Agent": "xiaoshu-companion-readonly/1.0", "Accept": "application/json"}
        try:
            data = await self._http_get_json(url, headers)
            extract = str(data.get("extract") or "").strip()[:500]
            if not extract:
                return {"ok": False, "error": f"未找到词条摘要：{topic}"}, "error"
            return {
                "ok": True,
                "title": str(data.get("title") or topic),
                "extract": extract,
            }, "ok"
        except Exception as exc:
            return {"ok": False, "error": f"科普词条查询失败：{exc}"}, "error"

    async def _tool_parent_node_tasks(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.member_role != "parent":
            return {"ok": False, "error": "仅家长角色允许查看电脑端节点任务"}, "rejected"
        if not self.agent_policy.get("allow_node_tasks"):
            return {"ok": False, "error": "当前家长成员已关闭电脑端任务查看权限"}, "rejected"
        limit = max(1, min(20, int(args.get("limit") or 8)))
        snap = query_node_tasks(self.ab_db_path, limit=limit)
        return snap, ("ok" if snap.get("ok") else "error")

    async def _tool_parent_fs_read(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.member_role != "parent":
            return {"ok": False, "error": "仅家长角色允许读取主机目录/文件"}, "rejected"
        read_paths = list(self.agent_policy.get("read_paths") or [])
        path = str(args.get("path") or "").strip()
        max_chars = max(200, min(6000, int(args.get("max_chars") or 3000)))
        return parent_fs_read(path, read_paths, max_chars=max_chars)

    async def _tool_parent_fs_write(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.member_role != "parent":
            return {"ok": False, "error": "仅家长角色允许写入主机文件"}, "rejected"
        write_paths = list(self.agent_policy.get("write_paths") or [])
        if not write_paths:
            return {"ok": False, "error": "当前家长未配置可写目录白名单（默认关闭写入）"}, "rejected"
        path = str(args.get("path") or "").strip()
        content = str(args.get("content") or "")
        mode = str(args.get("mode") or "overwrite").strip().lower()
        if mode not in ("overwrite", "append"):
            mode = "overwrite"
        return parent_fs_write(path, content, write_paths, mode=mode)

    async def _tool_cn_web_video_search(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if not (self.ai_prefs.get("web_search_enabled") or self.ai_prefs.get("recommend_links_enabled")):
            return {"ok": False, "error": "当前成员未开启联网搜索或推荐链接开关"}, "rejected"
        allow_cn = bool(self.ai_prefs.get("cn_resources_enabled", True))
        allow_overseas = bool(self.ai_prefs.get("overseas_resources_enabled", False))
        if not allow_cn and not allow_overseas:
            return {"ok": False, "error": "当前成员同时关闭了国内与国外资源开关"}, "rejected"
        query = str(args.get("query") or "").strip()[:120]
        if not query:
            return {"ok": False, "error": "搜索关键词不能为空"}, "rejected"
        include_videos = bool(args.get("include_videos", True))
        sites = list(self.ai_prefs.get("resource_sites") or self.ai_prefs.get("cn_video_sites") or [])
        res = await search_cn_knowledge_and_videos(
            query,
            include_web=bool(self.ai_prefs.get("web_search_enabled", True)),
            include_videos=include_videos and bool(self.ai_prefs.get("recommend_links_enabled", True)),
            resource_sites=sites or None,
            allow_cn=allow_cn,
            allow_overseas=allow_overseas,
            child_safe_only=bool(self.ai_prefs.get("child_safe_filter_enabled", False)),
            http_client=self.http_client,
        )
        return res, ("ok" if res.get("ok") else "error")

    async def _tool_propose_action(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if self.store is None:
            return {"ok": False, "error": "家庭数据库未初始化"}, "error"
        kind = str(args.get("kind") or "").strip()
        title = str(args.get("title") or "").strip()[:80]
        reason = str(args.get("reason") or "").strip()[:160]
        payload = args.get("payload")
        if kind not in ("new_member", "member_pref", "family_memory", "home_action") or not title:
            return {"ok": False, "error": "提案类型或标题无效"}, "rejected"
        if not isinstance(payload, dict):
            payload = {}
        prop = self.store.create_proposal(
            member_id=self.member_id,
            kind=kind,
            title=title,
            payload=payload,
            reason=reason,
        )
        return {
            "ok": True,
            "proposal_id": prop.id,
            "status": "pending_parent_approval",
            "message": "已生成待家长确认的提案，未直接执行。",
        }, "ok"


_STRONG_SENTENCE_END = set("。！？!?\n")
_SOFT_SENTENCE_END = set("，,；;：")


class IncrementalReplyExtractor:
    """Incrementally extract spoken reply sentences from streamed LLM tokens.

    Safely handles:
    - `<think>...</think>` reasoning spans (even split across arbitrary token chunks),
    - JSON envelope responses `{"reply": "...", "emotion": "...", "card": ...}` (including escapes),
    - Optional markdown ```json fences, and plain-text fallback replies.
    """

    def __init__(self) -> None:
        self._think_buf = ""
        self._in_think = False
        self._mode = "init"  # "init" | "json_seek" | "json_reply" | "json_done" | "plain"
        self._raw_prefix = ""
        self._json_seek_buf = ""
        self._escape = False
        self._unicode_hex: list[str] | None = None
        self._sentence_buf = ""
        self._emitted_count = 0
        self.emitted_text = ""

    def _strip_think_stream(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._think_buf += chunk
        out: list[str] = []
        while self._think_buf:
            if self._in_think:
                end_idx = self._think_buf.find("</think>")
                if end_idx != -1:
                    self._think_buf = self._think_buf[end_idx + len("</think>") :]
                    self._in_think = False
                    continue
                # Keep tail up to len("</think>") - 1 in case closing tag is split across chunks.
                if len(self._think_buf) > 7:
                    self._think_buf = self._think_buf[-7:]
                break
            start_idx = self._think_buf.find("<think>")
            if start_idx != -1:
                if start_idx > 0:
                    out.append(self._think_buf[:start_idx])
                self._think_buf = self._think_buf[start_idx + len("<think>") :]
                self._in_think = True
                continue
            # Preserve potential partial "<think>" prefix at end of buffer.
            keep = 0
            for k in range(min(6, len(self._think_buf)), 0, -1):
                if "<think>".startswith(self._think_buf[-k:]):
                    keep = k
                    break
            if keep > 0:
                emit_len = len(self._think_buf) - keep
                if emit_len > 0:
                    out.append(self._think_buf[:emit_len])
                    self._think_buf = self._think_buf[emit_len:]
                break
            out.append(self._think_buf)
            self._think_buf = ""
        return "".join(out)

    def _append_reply_chars(self, text: str, sentences: list[str]) -> None:
        for ch in text:
            self._sentence_buf += ch
            stripped = self._sentence_buf.strip()
            if not stripped:
                continue
            if ch in _STRONG_SENTENCE_END and len(stripped) >= 4:
                self._emit_sentence(stripped, sentences)
            elif ch in _SOFT_SENTENCE_END:
                threshold = 16 if self._emitted_count == 0 else 36
                if len(stripped) >= threshold:
                    self._emit_sentence(stripped, sentences)

    def _emit_sentence(self, text: str, sentences: list[str]) -> None:
        cleaned = text.strip()
        self._sentence_buf = ""
        if not cleaned:
            return
        self._emitted_count += 1
        self.emitted_text += cleaned
        sentences.append(cleaned)

    def _feed_json_reply_chars(self, text: str, sentences: list[str]) -> None:
        decoded: list[str] = []
        for ch in text:
            if self._mode != "json_reply":
                break
            if self._unicode_hex is not None:
                self._unicode_hex.append(ch)
                if len(self._unicode_hex) == 4:
                    hex_str = "".join(self._unicode_hex)
                    self._unicode_hex = None
                    try:
                        decoded.append(chr(int(hex_str, 16)))
                    except ValueError:
                        decoded.append("\\u" + hex_str)
                continue
            if self._escape:
                self._escape = False
                if ch == "n":
                    decoded.append("\n")
                elif ch == "r":
                    continue
                elif ch == "t":
                    decoded.append(" ")
                elif ch == "u":
                    self._unicode_hex = []
                elif ch in ('"', "\\", "/"):
                    decoded.append(ch)
                else:
                    decoded.append(ch)
                continue
            if ch == "\\":
                self._escape = True
                continue
            if ch == '"':
                self._mode = "json_done"
                break
            decoded.append(ch)
        if decoded:
            self._append_reply_chars("".join(decoded), sentences)

    def feed(self, token: str) -> list[str]:
        visible = self._strip_think_stream(token)
        if not visible:
            return []
        sentences: list[str] = []

        if self._mode == "init":
            self._raw_prefix += visible
            s = self._raw_prefix.lstrip()
            if not s:
                return []
            if s.startswith("```"):
                nl = s.find("\n")
                if nl == -1:
                    return []
                s = s[nl + 1 :].lstrip()
                if not s:
                    return []
            if s.startswith("{"):
                self._mode = "json_seek"
                self._json_seek_buf = s
                visible = ""
            elif len(s) >= 2 and not s.startswith("`"):
                self._mode = "plain"
                self._append_reply_chars(s, sentences)
                return sentences
            else:
                return []

        if self._mode == "json_seek":
            if visible:
                self._json_seek_buf += visible
            m = re.search(r'"reply"\s*:\s*"', self._json_seek_buf)
            if m:
                rest = self._json_seek_buf[m.end() :]
                self._json_seek_buf = ""
                self._mode = "json_reply"
                if rest:
                    self._feed_json_reply_chars(rest, sentences)
            return sentences

        if self._mode == "json_reply":
            self._feed_json_reply_chars(visible, sentences)
            return sentences

        if self._mode == "plain":
            self._append_reply_chars(visible, sentences)
            return sentences

        return sentences

    def flush(self) -> list[str]:
        sentences: list[str] = []
        if not self._in_think and self._think_buf:
            tail = self._think_buf
            self._think_buf = ""
            if self._mode == "plain":
                self._append_reply_chars(tail, sentences)
            elif self._mode == "json_reply":
                self._feed_json_reply_chars(tail, sentences)
        if self._mode == "init" and self._raw_prefix.strip():
            s = self._raw_prefix.strip()
            if not s.startswith("{") and not s.startswith("```"):
                self._append_reply_chars(s, sentences)
        leftover = self._sentence_buf.strip()
        if leftover:
            self._emit_sentence(leftover, sentences)
        return sentences


async def run_openai_compatible_agent(
    *,
    api_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str = "",
    timeout_s: float = 60.0,
    enable_tools: bool = True,
    max_steps: int = 3,
    tool_executor: HostToolExecutor | None = None,
    http_client: httpx.AsyncClient | None = None,
    extra_body: dict[str, Any] | None = None,
    on_reply_sentence: Callable[[str], Awaitable[None]] | None = None,
) -> CloudAgentResult:
    """Run an OpenAI-compatible chat completion with optional host-side tool loop.

    ``extra_body`` is merged into every request (e.g. local Qwen4 thinking-off flags).
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    convo = list(messages)
    steps: list[AgentOpStep] = []
    reported_model = ""
    tool_fallback = False
    use_tools = bool(enable_tools and tool_executor is not None and max_steps > 0)
    capped_steps = max(1, min(5, int(max_steps))) if use_tools else 0

    async def _post(body: dict[str, Any]) -> httpx.Response:
        if http_client is not None:
            return await http_client.post(api_url, headers=headers, json=body, follow_redirects=False)
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as client:
            return await client.post(api_url, headers=headers, json=body)

    rounds_left = capped_steps + 1
    while rounds_left > 0:
        if tool_executor is not None:
            tool_executor.require_current_turn()
        rounds_left -= 1
        req_body: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "temperature": 0.4,
        }
        if extra_body:
            req_body.update(extra_body)
        # Only expose tools when we still have budget for another tool step
        if use_tools and rounds_left > 0:
            req_body["tools"] = (
                tool_executor.available_tools() if tool_executor is not None else CLOUD_AGENT_TOOLS
            )
            req_body["tool_choice"] = "auto"

        # Stream final direct completion when caller wants early sentence-level TTS prefetch.
        can_stream = bool(on_reply_sentence is not None and "tools" not in req_body and http_client is None)
        if can_stream:
            stream_body = dict(req_body)
            stream_body["stream"] = True
            extractor = IncrementalReplyExtractor()
            chunks_raw: list[str] = []
            stream_ok = False
            try:
                async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as sclient:
                    async with sclient.stream("POST", api_url, headers=headers, json=stream_body) as sresp:
                        ctype = (sresp.headers.get("content-type") or "").lower()
                        if sresp.status_code == 200 and "event-stream" in ctype:
                            stream_ok = True
                            async for line in sresp.aiter_lines():
                                if not line:
                                    continue
                                sline = line.strip()
                                if not sline.startswith("data:"):
                                    continue
                                payload_str = sline[5:].strip()
                                if payload_str == "[DONE]":
                                    break
                                try:
                                    ev = json.loads(payload_str)
                                except json.JSONDecodeError:
                                    continue
                                if isinstance(ev, dict) and ev.get("model"):
                                    reported_model = str(ev["model"])
                                ev_choices = ev.get("choices") or []
                                if not ev_choices:
                                    continue
                                delta = ev_choices[0].get("delta") or {}
                                piece = delta.get("content")
                                if not piece:
                                    continue
                                piece_str = str(piece)
                                chunks_raw.append(piece_str)
                                for sent in extractor.feed(piece_str):
                                    assert on_reply_sentence is not None
                                    await on_reply_sentence(sent)
                            for sent in extractor.flush():
                                assert on_reply_sentence is not None
                                await on_reply_sentence(sent)
            except Exception as exc:
                if chunks_raw:
                    logger.warning("Streaming completion interrupted mid-reply (%s); using partial content", exc)
                    stream_ok = True
                else:
                    logger.debug("Streaming completion unavailable (%s); falling back to non-streaming POST", exc)
            if tool_executor is not None:
                tool_executor.require_current_turn()
            if stream_ok:
                return CloudAgentResult(
                    raw_content="".join(chunks_raw).strip(),
                    reported_model=reported_model,
                    op_steps=steps,
                    tool_fallback=tool_fallback,
                )

        resp = await _post(req_body)
        if tool_executor is not None:
            tool_executor.require_current_turn()
        if resp.status_code in (400, 422) and "tools" in req_body:
            # Some free routed models (e.g. Kilo AutoFree dynamic backends) may not support OpenAI tools.
            logger.info("Model %s rejected tools param (%s); retrying without tools", model, resp.status_code)
            req_body.pop("tools", None)
            req_body.pop("tool_choice", None)
            use_tools = False
            tool_fallback = True
            steps.append(
                AgentOpStep(
                    tool_name="tool_schema_fallback",
                    args_summary=f"model={model}",
                    result_summary=f"HTTP {resp.status_code}, fallback to direct completion",
                    status="fallback",
                    elapsed_ms=0,
                )
            )
            resp = await _post(req_body)
            if tool_executor is not None:
                tool_executor.require_current_turn()

        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("model"):
            reported_model = str(data["model"])

        choices = data.get("choices") or []
        if not choices:
            return CloudAgentResult(
                raw_content="",
                reported_model=reported_model,
                op_steps=steps,
                tool_fallback=tool_fallback,
            )
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        if tool_calls and tool_executor is not None and rounds_left > 0:
            # Only advertise calls that will have a paired tool message. Keep the
            # first occurrence of each ID within this batch, never a changed replay.
            batch: dict[str, dict[str, Any]] = {}
            for index, call in enumerate(tool_calls[:4]):
                key = str(call.get("id") or "").strip()
                if not key and tool_executor.turn is not None:
                    continue  # no stable identity for a session-bound dispatch
                key = key or f"call_{len(steps) + index}"
                batch.setdefault(key, {**call, "id": key})
            if not batch:
                raise ValueError("Tool response contains no usable call ID")
            convo.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": list(batch.values()),
                }
            )
            for tc_id, tc in batch.items():
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                fn_args = fn.get("arguments") or "{}"
                tool_res, step = await tool_executor.execute(fn_name, fn_args, call_id=tc_id)
                step_quality, train_worth, recovery_hint = classify_step_and_recovery(
                    tool_name=step.tool_name,
                    args_summary="",
                    result=tool_res if isinstance(tool_res, dict) else {},
                    status=step.status,
                    prior_steps=steps,
                )
                step.step_quality = step_quality
                step.train_worth = train_worth
                step.recovery_hint = recovery_hint
                steps.append(step)
                # Explicit step-budget + PyRUA-style evidence verification feedback so the model
                # verifies state changes and avoids blind retries.
                tool_payload = dict(tool_res)
                tool_payload["_verification"] = {
                    "step_quality": step_quality,
                    "evidence_ok": step_quality in ("valid_observation", "valid_tool", "recovery"),
                    "recovery_hint": recovery_hint,
                }
                tool_payload["_budget"] = {
                    "remaining_tool_rounds": max(0, rounds_left - 1),
                    "steps_used": len(steps),
                }
                convo.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": json.dumps(tool_payload, ensure_ascii=False),
                    }
                )
            continue

        content = str(msg.get("content") or "").strip()
        return CloudAgentResult(
            raw_content=content,
            reported_model=reported_model,
            op_steps=steps,
            tool_fallback=tool_fallback,
        )

    return CloudAgentResult(
        raw_content="",
        reported_model=reported_model,
        op_steps=steps,
        tool_fallback=tool_fallback,
    )


async def record_and_sync_op_logs(
    *,
    store: HouseholdStore | None,
    ab: AgentBridgeAdapter | None,
    member_id: str,
    member_role: str,
    session_id: str,
    backend: str,
    model: str,
    steps: list[AgentOpStep],
    turn_summary: str,
    turn_elapsed_ms: int,
    turn_status: str = "ok",
) -> list[int]:
    """Persist every tool step + turn summary to local SQLite and sync to AB (`companion_op_log`)."""
    scope = FAMILY_SHARED_SCOPE if member_role == "guest" else memory_scope_for_member(member_id)
    all_ops = list(steps) + [
        AgentOpStep(
            tool_name="cloud_turn",
            args_summary=f"backend={backend}, tools={len(steps)}",
            result_summary=turn_summary[:320],
            status=turn_status,
            elapsed_ms=turn_elapsed_ms,
            step_quality="valid_tool" if turn_status == "ok" else "failed",
            train_worth=1 if turn_status == "ok" else 0,
        )
    ]
    recorded_ids: list[int] = []
    for step in all_ops:
        op_id = 0
        if store is not None:
            op_id = store.record_agent_op(
                member_id=member_id,
                session_id=session_id,
                backend=backend,
                model=model,
                tool_name=step.tool_name,
                args_summary="",
                result_summary="",
                status=step.status,
                elapsed_ms=step.elapsed_ms,
                step_quality=step.step_quality,
                train_worth=step.train_worth,
                recovery_hint="",
            )
            recorded_ids.append(op_id)
        if ab is not None and member_role != "guest":
            ok, key_or_err = await ab.save_op_log(
                scope=scope,
                backend=backend,
                model=model,
                tool_name=step.tool_name,
                summary="tool metadata",
                status=step.status,
                elapsed_ms=step.elapsed_ms,
            )
            if ok and op_id and store is not None:
                store.mark_agent_op_synced(op_id, key_or_err)
    return recorded_ids
