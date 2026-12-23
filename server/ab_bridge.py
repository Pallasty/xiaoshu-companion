"""Bridge to local Agent-Bridge daemon-http (:7878) and scoped `family:*` long-term memory."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import httpx

from .config import SETTINGS
from .memory_policy import RECALL_TOPIC

logger = logging.getLogger("xiaoshu.ab_bridge")

FAMILY_MEMORY_KIND = "family_memory"
COMPANION_OP_LOG_KIND = "companion_op_log"
FAMILY_SHARED_SCOPE = "family:shared"
FAMILY_PARENT_SCOPE = "family:parent"


def is_valid_family_scope(scope: str) -> bool:
    """Strictly validate that a scope belongs to the isolated `family:*` namespace."""
    s = (scope or "").strip()
    if s in (FAMILY_SHARED_SCOPE, FAMILY_PARENT_SCOPE):
        return True
    return bool(re.fullmatch(r"family:member:[a-z0-9_-]{1,32}", s))


def allowed_scopes_for(member_id: str, member_role: str) -> list[str]:
    """Return the ordered list of Agent-Bridge memory scopes readable by a household member."""
    scopes = [f"family:member:{member_id}", FAMILY_SHARED_SCOPE]
    if member_role == "parent":
        scopes.append(FAMILY_PARENT_SCOPE)
    return [s for s in scopes if is_valid_family_scope(s)]


@dataclass(frozen=True)
class AbStatus:
    reachable: bool
    resident_name: str
    node_id: str = ""
    detail: str = ""


@dataclass(frozen=True)
class FamilyMemoryItem:
    key: str
    scope: str
    content: str
    tags: list[str]
    updated_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "scope": self.scope,
            "content": self.content,
            "tags": self.tags,
            "updated_at": self.updated_at,
        }


class AgentBridgeAdapter:
    """Keeps Xiaoshu Companion decoupled from AB internals.

    - Health & node identity via daemon-http (:7878)
    - Long-term `family:*` memory read/write via `agent-cli memory`, strictly isolated
      from `project:*` and `global` developer memories.
    """

    def __init__(
        self,
        base_url: str = SETTINGS.ab_http_url,
        *,
        cli_bin: str = SETTINGS.ab_cli_bin,
        db_path: str = SETTINGS.ab_db_path,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cli_bin = cli_bin
        if not db_path or not Path(db_path).is_absolute():
            raise ValueError("家庭记忆需要独立数据库的绝对路径")
        path = Path(db_path).resolve()
        if path in {
            (Path.home() / d / "agent-bridge/state.db").resolve()
            for d in (".local/share", ".agent-bridge-secure/data")
        }:
            raise ValueError("请使用独立的 AB 家庭分区")
        self.db_path = str(path)

    async def get_status(self) -> AbStatus:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                health = await client.get(f"{self.base_url}/healthz")
                if health.status_code != 200:
                    return AbStatus(
                        reachable=False,
                        resident_name="小树",
                        detail=f"healthz status={health.status_code}",
                    )
                ident_resp = await client.get(f"{self.base_url}/identity")
                node_id = ""
                if ident_resp.status_code == 200:
                    data = ident_resp.json()
                    node_id = str(data.get("node") or data.get("node_id") or data.get("host_id") or "")
                return AbStatus(
                    reachable=True,
                    resident_name="小树",
                    node_id=node_id,
                    detail="connected",
                )
        except Exception as exc:
            logger.debug("AB daemon-http not reachable: %s", exc)
            return AbStatus(
                reachable=False,
                resident_name="小树",
                detail=str(exc),
            )

    def _build_cli_cmd(self, subargs: list[str]) -> list[str]:
        return [self.cli_bin, "memory", "--db", self.db_path, *subargs]

    async def _run_cli(self, subargs: list[str], *, timeout_s: float = 4.0) -> tuple[int, str, str]:
        cmd = self._build_cli_cmd(subargs)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            return (
                proc.returncode or 0,
                stdout.decode("utf-8", errors="replace").strip(),
                stderr.decode("utf-8", errors="replace").strip(),
            )
        except (TimeoutError, asyncio.CancelledError) as exc:
            if "proc" in locals() and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return (1, "", "agent-cli timeout")
        except OSError as exc:
            logger.warning("agent-cli memory %s failed (%s)", subargs[0], type(exc).__name__)
            return (1, "", str(exc))

    @staticmethod
    def _parse_items(raw_json: str, allowed_scopes: set[str]) -> list[FamilyMemoryItem]:
        if not raw_json:
            return []
        try:
            data = json.loads(raw_json)
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        items: list[FamilyMemoryItem] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            # Search wraps each hit with a score. List returns the record itself.
            entry = entry.get("record", entry)
            if not isinstance(entry, dict) or entry.get("kind") != FAMILY_MEMORY_KIND:
                continue
            scope = str(entry.get("scope") or "").strip()
            status = str(entry.get("status") or "active").strip().lower()
            # Double isolation: must be a valid family:* scope AND inside caller's allowed_scopes
            if status != "active" or not is_valid_family_scope(scope) or scope not in allowed_scopes:
                continue
            if not isinstance(entry.get("key"), str) or not isinstance(entry.get("content"), str):
                continue
            if not isinstance(entry.get("updated_at", 0), int) or not isinstance(entry.get("tags", []), list):
                continue
            items.append(
                FamilyMemoryItem(
                    key=str(entry.get("key") or ""),
                    scope=scope,
                    content=str(entry.get("content") or ""),
                    tags=[str(t) for t in (entry.get("tags") or [])],
                    updated_at=int(entry.get("updated_at") or 0),
                )
            )
        return items

    async def save_family_memory(
        self,
        *,
        scope: str,
        content: str,
        key: str | None = None,
        tags: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Persist a long-term memory entry strictly inside a `family:*` scope."""
        clean_scope = (scope or "").strip()
        if not is_valid_family_scope(clean_scope):
            return False, f"拒绝写入非家庭分区：{clean_scope}"
        clean_content = (content or "").strip()
        if not clean_content:
            return False, "记忆内容不能为空"

        mem_key = re.sub(r"[^a-zA-Z0-9_:-]+", "_", (key or "").strip())
        if mem_key.startswith("xs_verified_"):
            return False, "该标识仅供已核验的公共资源使用"
        if not mem_key:
            scope_slug = clean_scope.replace(":", "_")
            mem_key = f"{scope_slug}_{int(time.time() * 1000)}"

        merged_tags = [FAMILY_MEMORY_KIND, f"scope:{clean_scope}"]
        for t in tags or []:
            st = str(t).strip()
            if st and st not in merged_tags:
                merged_tags.append(st)

        rc, _out, err = await self._run_cli(
            [
                "save",
                mem_key,
                "--kind",
                FAMILY_MEMORY_KIND,
                "--scope",
                clean_scope,
                "--tags",
                ",".join(merged_tags),
                "--content",
                clean_content[:1000],
            ]
        )
        if rc != 0:
            return False, err or "agent-cli save failed"
        return True, mem_key

    async def list_family_memories(
        self,
        *,
        allowed_scopes: list[str],
        limit: int = 30,
    ) -> list[FamilyMemoryItem]:
        valid = {s for s in allowed_scopes if is_valid_family_scope(s)}
        if not valid:
            return []
        rc, out, _err = await self._run_cli(
            ["list", "--kind", FAMILY_MEMORY_KIND, "--json", "-n", str(max(20, limit * 3))]
        )
        if rc != 0:
            return []
        items = self._parse_items(out, valid)
        items.sort(key=lambda x: x.updated_at, reverse=True)
        return items[: max(1, int(limit))]

    async def search_family_memories(
        self,
        *,
        query: str,
        allowed_scopes: list[str],
        limit: int = 5,
    ) -> list[FamilyMemoryItem]:
        """Retrieve relevant scoped `family:*` memories for prompt assembly (never leaks dev memories)."""
        valid = {s for s in allowed_scopes if is_valid_family_scope(s)}
        if not valid:
            return []

        text = query.strip()[:120]
        if len(text) < 2 or limit <= 0:
            return []
        limit = min(limit, 50)
        # Do not pass the whole utterance as a process argument. Use literal
        # matching for CJK (the bundled CLI tokenizes unsegmented Han as a word).
        if re.fullmatch(r"[A-Za-z0-9_]{2,48}", text):
            rc, raw, _ = await self._run_cli(
                ["search", text, "--tags", FAMILY_MEMORY_KIND, "--json", "-n", str(limit * 5)]
            )
            if rc == 0:
                hits = self._parse_items(raw, valid)
                if hits:
                    return hits[:limit]
        return await asyncio.to_thread(self._literal_hits, text, sorted(valid), limit)

    def _literal_hits(self, text: str, scopes: list[str], limit: int) -> list[FamilyMemoryItem]:
        """Filter by scope before LIMIT. A miss must not turn into a recent-history feed."""
        terms = [text]
        # One narrow follow-up term for conversational Chinese.
        topic = RECALL_TOPIC.search(text)
        if topic and topic.group() != text:
            terms.append(topic.group())
        slots = ",".join("?" for _ in scopes)
        sql = f"""SELECT key, scope, content, tags, updated_at FROM memories
                  WHERE kind=? AND status='active' AND scope IN ({slots})
                  AND instr(lower(content), lower(?)) > 0
                  ORDER BY updated_at DESC, key LIMIT ?"""
        try:
            uri = Path(self.db_path).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.4)) as conn:
                for term in terms:
                    rows = conn.execute(sql, (FAMILY_MEMORY_KIND, *scopes, term, limit)).fetchall()
                    if rows:
                        return [FamilyMemoryItem(k, sc, body, json.loads(tags), updated)
                                for k, sc, body, tags, updated in rows]
        except (sqlite3.Error, ValueError, TypeError) as exc:
            logger.warning("Family recall unavailable (%s)", type(exc).__name__)
        return []

    def memory_ready(self) -> bool:
        """Local readiness independent of daemon HTTP liveness."""
        try:
            path = Path(self.db_path)
            if not path.is_file() or not Path(self.cli_bin).is_file():
                return False
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.3)) as conn:
                conn.execute("SELECT key,scope,content,tags,updated_at,kind,status FROM memories LIMIT 0")
                return True
        except (sqlite3.Error, OSError):
            return False

    async def delete_family_memory(self, key: str, *, allowed_scopes: list[str]) -> tuple[bool, str]:
        """Delete a memory only if it exists inside the caller's allowed `family:*` scopes."""
        existing = await self.list_family_memories(allowed_scopes=allowed_scopes, limit=200)
        if not any(item.key == key for item in existing):
            return False, "未找到该家庭长期记忆或无权删除"
        rc, _out, err = await self._run_cli(["delete", key])
        if rc != 0:
            return False, err or "delete failed"
        return True, "ok"

    async def save_op_log(
        self,
        *,
        scope: str,
        backend: str,
        model: str,
        tool_name: str,
        summary: str,
        status: str = "ok",
        elapsed_ms: int = 0,
        tags: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Write a cloud-agent operation record back into Agent-Bridge memory (`companion_op_log`)."""
        clean_scope = (scope or "").strip()
        if not is_valid_family_scope(clean_scope):
            return False, f"拒绝写入非家庭分区操作记录：{clean_scope}"
        clean_summary = (summary or "").strip()
        if not clean_summary:
            return False, "操作记录摘要不能为空"

        safe_backend = re.sub(r"[^a-zA-Z0-9_-]+", "_", (backend or "cloud").strip())[:24]
        safe_tool = re.sub(r"[^a-zA-Z0-9_-]+", "_", (tool_name or "turn").strip())[:32]
        scope_slug = clean_scope.replace(":", "_")
        mem_key = f"op_{scope_slug}_{safe_backend}_{safe_tool}_{int(time.time() * 1000)}"

        merged_tags = [
            COMPANION_OP_LOG_KIND,
            f"scope:{clean_scope}",
            f"backend:{safe_backend}",
            f"tool:{safe_tool}",
            f"status:{status}",
        ]
        for t in tags or []:
            st = str(t).strip()
            if st and st not in merged_tags:
                merged_tags.append(st)

        content = (
            f"[{safe_backend}"
            + (f"/{model}" if model else "")
            + f"] {safe_tool} ({status}, {int(elapsed_ms)}ms): {clean_summary}"
        )[:1000]

        rc, _out, err = await self._run_cli(
            [
                "save",
                mem_key,
                "--kind",
                COMPANION_OP_LOG_KIND,
                "--scope",
                clean_scope,
                "--tags",
                ",".join(merged_tags),
                "--content",
                content,
            ]
        )
        if rc != 0:
            return False, err or "agent-cli save_op_log failed"
        return True, mem_key
