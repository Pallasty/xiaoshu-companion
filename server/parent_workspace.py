"""Parent-scoped host workspace access & Agent-Bridge node-task inspection.

Security model (Constitutional Core):
- Only `role == "parent"` members may hold non-empty `read_paths`, `write_paths`, or `allow_node_tasks`.
- Child and guest roles are ALWAYS denied at both schema-exposure and execution layers.
- Even when a parent configures broad roots, sensitive credential/secret paths are permanently
  denied after `Path.resolve()` (blocking `..` and symlink escapes).
- `write_paths` defaults to empty `[]` (write disabled by default until parent explicitly adds roots).
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_AB_STATE_DB = Path(
    os.environ.get(
        "AGENT_BRIDGE_DB",
        str(Path.home() / ".local" / "share" / "agent-bridge" / "state.db"),
    )
)

# Constitutional denylist — never readable or writable through companion agent tools.
_FORBIDDEN_PATH_PARTS = frozenset(
    {
        ".agent-bridge-secure",
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
    }
)
_FORBIDDEN_FILENAMES = frozenset(
    {
        "machine.env",
        "auth.json",
        ".credentials.json",
        "id_rsa",
        "id_ed25519",
        "shadow",
    }
)


def is_forbidden_sensitive_path(resolved: Path) -> bool:
    """Return True if a resolved path touches permanently protected credential/secret locations."""
    parts = set(resolved.parts)
    if parts & _FORBIDDEN_PATH_PARTS:
        return True
    if resolved.name in _FORBIDDEN_FILENAMES:
        return True
    if str(resolved).startswith("/etc/shadow") or str(resolved).startswith("/proc/"):
        return True
    return False


def normalize_policy_paths(raw_paths: Any, *, max_items: int = 12) -> list[str]:
    """Sanitize parent-configured directory roots into unique normalized absolute path strings."""
    if isinstance(raw_paths, str):
        candidates = [line.strip() for line in raw_paths.replace(",", "\n").splitlines()]
    elif isinstance(raw_paths, list):
        candidates = [str(item).strip() for item in raw_paths]
    else:
        return []

    out: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute():
            continue
        try:
            resolved = p.resolve(strict=False)
        except Exception:
            continue
        if is_forbidden_sensitive_path(resolved):
            continue
        s = str(resolved)
        if s not in out:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def validate_policy_path(target_raw: str, allowed_roots: list[str]) -> tuple[Path | None, str]:
    """Resolve `target_raw` and verify it is non-sensitive and inside at least one allowed root."""
    if not allowed_roots:
        return None, "该家长成员尚未配置允许的目录白名单"
    raw = (target_raw or "").strip()
    if not raw:
        return None, "路径不能为空"
    target = Path(raw).expanduser()
    if not target.is_absolute():
        return None, "请提供绝对路径"
    try:
        resolved = target.resolve(strict=False)
    except Exception as exc:
        return None, f"路径解析失败：{exc}"

    if is_forbidden_sensitive_path(resolved):
        return None, "该路径属于受保护的敏感凭据/系统区域，永久禁止访问"

    for root_str in allowed_roots:
        try:
            root = Path(root_str).expanduser().resolve(strict=False)
        except Exception:
            continue
        if is_forbidden_sensitive_path(root):
            continue
        if resolved == root or root in resolved.parents:
            return resolved, "ok"

    return None, f"路径不在允许的白名单目录内：{resolved}"


def parent_fs_read(target_raw: str, allowed_roots: list[str], *, max_chars: int = 4000) -> tuple[dict[str, Any], str]:
    """Read a text file excerpt or list a directory inside parent's `read_paths` whitelist."""
    resolved, reason = validate_policy_path(target_raw, allowed_roots)
    if resolved is None:
        return {"ok": False, "error": reason}, "rejected"
    if not resolved.exists():
        return {"ok": False, "error": f"路径不存在：{resolved}"}, "error"
    if resolved.is_dir():
        entries = []
        try:
            for item in sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name))[:50]:
                if is_forbidden_sensitive_path(item.resolve(strict=False)):
                    continue
                entries.append(
                    {
                        "name": item.name,
                        "kind": "dir" if item.is_dir() else "file",
                        "size": item.stat().st_size if item.is_file() else 0,
                    }
                )
        except Exception as exc:
            return {"ok": False, "error": f"读取目录失败：{exc}"}, "error"
        return {"ok": True, "path": str(resolved), "kind": "dir", "entries": entries}, "ok"

    try:
        text = resolved.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"ok": False, "error": f"读取文件失败：{exc}"}, "error"
    truncated = len(text) > max_chars
    return {
        "ok": True,
        "path": str(resolved),
        "kind": "file",
        "truncated": truncated,
        "content": text[:max_chars],
    }, "ok"


def parent_fs_write(
    target_raw: str,
    content: str,
    allowed_roots: list[str],
    *,
    mode: str = "overwrite",
    max_bytes: int = 65536,
) -> tuple[dict[str, Any], str]:
    """Write or append UTF-8 text inside parent's explicitly configured `write_paths` whitelist."""
    resolved, reason = validate_policy_path(target_raw, allowed_roots)
    if resolved is None:
        return {"ok": False, "error": reason}, "rejected"
    if resolved.exists() and resolved.is_dir():
        return {"ok": False, "error": "目标路径是目录，不能作为文件写入"}, "rejected"
    payload = content or ""
    raw_bytes = payload.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        return {"ok": False, "error": f"写入内容超过上限（{max_bytes} 字节）"}, "rejected"
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append":
            with resolved.open("a", encoding="utf-8") as fh:
                fh.write(payload)
        else:
            resolved.write_text(payload, encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"写入文件失败：{exc}"}, "error"
    return {
        "ok": True,
        "path": str(resolved),
        "mode": "append" if mode == "append" else "overwrite",
        "bytes_written": len(raw_bytes),
    }, "ok"


def query_node_tasks(db_path: Path | None = None, *, limit: int = 10) -> dict[str, Any]:
    """Read-only snapshot of running/recent Agent-Bridge computer-node sessions, plans, and presence."""
    path = db_path or DEFAULT_AB_STATE_DB
    lim = max(1, min(30, int(limit)))
    if 'XIAOSHU_TASK_VIEW' in os.environ:
        from .task_broker import TaskClient, call
        try:
            return call(TaskClient().path, 'tasks', limit=lim)
        except (OSError, RuntimeError, ValueError):
            return {'ok': False, 'error': '任务代理不可用'}
    if not path.is_file():
        return {
            "ok": False,
            "error": f"未找到 Agent-Bridge 状态库：{path}",
            "active_sessions": [],
            "recent_sessions": [],
            "recent_plans": [],
            "online_presence": [],
        }

    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
    except Exception as exc:
        return {
            "ok": False,
            "error": f"无法只读打开 Agent-Bridge 状态库：{exc}",
            "active_sessions": [],
            "recent_sessions": [],
            "recent_plans": [],
            "online_presence": [],
        }

    try:
        active_rows = conn.execute(
            """
            SELECT id, runtime_id, cwd, started_at, ended_at, exit_code, proc_pid
            FROM sessions
            WHERE ended_at IS NULL OR ended_at = 0 OR ended_at = ''
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()
        recent_rows = conn.execute(
            """
            SELECT id, runtime_id, cwd, started_at, ended_at, exit_code
            FROM sessions
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()
        plan_rows = conn.execute(
            """
            SELECT plan_id, title, steps_json, updated_at
            FROM plans
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()
        presence_rows = conn.execute(
            """
            SELECT session_id, name, node, project, role, cwd, last_heartbeat_at
            FROM agent_presence
            ORDER BY last_heartbeat_at DESC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()
    except Exception as exc:
        return {
            "ok": False,
            "error": f"查询节点任务失败：{exc}",
            "active_sessions": [],
            "recent_sessions": [],
            "recent_plans": [],
            "online_presence": [],
        }
    finally:
        conn.close()

    def _plan_progress(steps_raw: Any) -> dict[str, Any]:
        try:
            steps = json.loads(steps_raw or "[]")
        except Exception:
            steps = []
        if not isinstance(steps, list):
            steps = []
        total = len(steps)
        done = sum(
            1
            for s in steps
            if isinstance(s, dict) and str(s.get("status") or "").lower() in ("done", "completed", "passed")
        )
        in_prog = [
            str(s.get("title") or s.get("description") or s.get("id") or "")[:60]
            for s in steps
            if isinstance(s, dict) and str(s.get("status") or "").lower() in ("in_progress", "running", "active")
        ]
        return {"total_steps": total, "done_steps": done, "in_progress": in_prog[:3]}

    return {
        "ok": True,
        "db_path": str(path),
        "active_sessions": [
            {
                "id": str(r["id"]),
                "runtime_id": str(r["runtime_id"] or ""),
                "cwd": str(r["cwd"] or ""),
                "started_at": r["started_at"],
                "pid": r["proc_pid"],
            }
            for r in active_rows
        ],
        "recent_sessions": [
            {
                "id": str(r["id"]),
                "runtime_id": str(r["runtime_id"] or ""),
                "cwd": str(r["cwd"] or ""),
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                "exit_code": r["exit_code"],
            }
            for r in recent_rows
        ],
        "recent_plans": [
            {
                "plan_id": str(r["plan_id"]),
                "title": str(r["title"] or "")[:80],
                "updated_at": r["updated_at"],
                **_plan_progress(r["steps_json"]),
            }
            for r in plan_rows
        ],
        "online_presence": [
            {
                "session_id": str(r["session_id"]),
                "name": str(r["name"] or ""),
                "node": str(r["node"] or ""),
                "project": str(r["project"] or ""),
                "role": str(r["role"] or ""),
                "cwd": str(r["cwd"] or ""),
                "last_heartbeat_at": r["last_heartbeat_at"],
            }
            for r in presence_rows
        ],
    }
