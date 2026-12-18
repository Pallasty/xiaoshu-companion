"""Local SQLite store for household member profiles and 30-day raw conversation history."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_ROLES = ("child", "parent", "guest")

DEFAULT_MEMBERS: tuple[tuple[str, str, str, str], ...] = (
    ("child", "小朋友", "child", "🌱"),
    ("dad", "爸爸", "parent", "👨"),
    ("mom", "妈妈", "parent", "👩"),
    ("guest", "访客", "guest", "👋"),
)


def sanitize_member_id(raw: str) -> str:
    """Normalize a member identifier to a safe lowercase slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip().lower()).strip("_")
    return cleaned[:32]


def memory_scope_for_member(member_id: str) -> str:
    """Return the Agent-Bridge long-term memory scope for a household member."""
    return f"family:member:{member_id}"


@dataclass(frozen=True)
class MemberProfile:
    member_id: str
    display_name: str
    role: str  # "child" | "parent" | "guest"
    avatar_emoji: str
    memory_scope: str
    voice_pref: str = ""
    created_at: int = 0
    updated_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "display_name": self.display_name,
            "role": self.role,
            "avatar_emoji": self.avatar_emoji,
            "memory_scope": self.memory_scope,
            "voice_pref": self.voice_pref,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class HouseholdStore:
    """Thread-safe local SQLite store for family members and 30-day raw text turns.

    Audio bytes are never persisted here; only text turns, route metadata, and timestamps
    are stored, with automatic expiration after `retention_days` (default 30 days).
    """

    def __init__(self, db_path: Path, *, retention_days: int = 30) -> None:
        self.db_path = Path(db_path)
        self.retention_days = max(1, int(retention_days))
        self._lock = threading.RLock()
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS members (
                    member_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    avatar_emoji TEXT NOT NULL DEFAULT '🌱',
                    memory_scope TEXT NOT NULL,
                    voice_pref TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    member_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    device_name TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    route TEXT NOT NULL,
                    asr_ms INTEGER NOT NULL DEFAULT 0,
                    llm_ms INTEGER NOT NULL DEFAULT 0,
                    total_ms INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_member_created
                    ON turns (member_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_turns_created
                    ON turns (created_at);
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM members").fetchone()[0]
            if count == 0:
                now = int(time.time())
                for mid, name, role, emoji in DEFAULT_MEMBERS:
                    conn.execute(
                        """
                        INSERT INTO members (
                            member_id, display_name, role, avatar_emoji,
                            memory_scope, voice_pref, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, '', ?, ?)
                        """,
                        (mid, name, role, emoji, memory_scope_for_member(mid), now, now),
                    )
        self.purge_expired_turns()

    @staticmethod
    def _row_to_member(row: sqlite3.Row) -> MemberProfile:
        return MemberProfile(
            member_id=str(row["member_id"]),
            display_name=str(row["display_name"]),
            role=str(row["role"]),
            avatar_emoji=str(row["avatar_emoji"]),
            memory_scope=str(row["memory_scope"]),
            voice_pref=str(row["voice_pref"] or ""),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
        )

    def list_members(self) -> list[MemberProfile]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM members
                ORDER BY
                    CASE role WHEN 'child' THEN 0 WHEN 'parent' THEN 1 ELSE 2 END,
                    created_at ASC,
                    member_id ASC
                """
            ).fetchall()
            return [self._row_to_member(r) for r in rows]

    def get_member(self, member_id: str) -> MemberProfile | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM members WHERE member_id = ?",
                (member_id,),
            ).fetchone()
            return self._row_to_member(row) if row else None

    def resolve_member(self, member_id: str | None = None) -> MemberProfile:
        """Return requested member, or fallback to default 'child' / first available member."""
        if member_id:
            found = self.get_member(member_id)
            if found is not None:
                return found
        fallback = self.get_member("child")
        if fallback is not None:
            return fallback
        members = self.list_members()
        if members:
            return members[0]
        # Should never happen because init_db seeds defaults.
        return self.upsert_member("child", "小朋友", "child", "🌱")

    def upsert_member(
        self,
        member_id: str,
        display_name: str,
        role: str = "child",
        avatar_emoji: str = "",
        voice_pref: str = "",
    ) -> MemberProfile:
        clean_name = (display_name or "").strip()[:24]
        if not clean_name:
            raise ValueError("display_name is required")
        clean_role = role if role in VALID_ROLES else "child"
        slug = sanitize_member_id(member_id)
        if not slug:
            slug = f"m_{int(time.time() * 1000) % 100000000:x}"
        default_emoji = {"child": "🌱", "parent": "🧑", "guest": "👋"}[clean_role]
        emoji = (avatar_emoji or default_emoji).strip()[:4]
        scope = memory_scope_for_member(slug)
        now = int(time.time())

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM members WHERE member_id = ?",
                (slug,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE members
                    SET display_name = ?, role = ?, avatar_emoji = ?,
                        memory_scope = ?, voice_pref = ?, updated_at = ?
                    WHERE member_id = ?
                    """,
                    (clean_name, clean_role, emoji, scope, voice_pref.strip()[:32], now, slug),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO members (
                        member_id, display_name, role, avatar_emoji,
                        memory_scope, voice_pref, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (slug, clean_name, clean_role, emoji, scope, voice_pref.strip()[:32], now, now),
                )
            row = conn.execute("SELECT * FROM members WHERE member_id = ?", (slug,)).fetchone()
            return self._row_to_member(row)

    def delete_member(self, member_id: str) -> tuple[bool, str]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM members").fetchone()[0]
            if total <= 1:
                return False, "至少需要保留一位家庭成员"
            cur = conn.execute("DELETE FROM members WHERE member_id = ?", (member_id,))
            if cur.rowcount == 0:
                return False, "未找到该成员"
            conn.execute("DELETE FROM turns WHERE member_id = ?", (member_id,))
            return True, "ok"

    def record_turn(
        self,
        *,
        member_id: str,
        session_id: str,
        device_name: str,
        user_text: str,
        assistant_text: str,
        route: str,
        asr_ms: int = 0,
        llm_ms: int = 0,
        total_ms: int = 0,
        created_at: int | None = None,
    ) -> int:
        ts = int(created_at if created_at is not None else time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO turns (
                    member_id, session_id, device_name, user_text, assistant_text,
                    route, asr_ms, llm_ms, total_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    member_id,
                    session_id,
                    device_name[:40],
                    user_text,
                    assistant_text,
                    route[:48],
                    int(asr_ms),
                    int(llm_ms),
                    int(total_ms),
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def _cutoff_ts(self, retention_days: int | None = None, now_ts: int | None = None) -> int:
        days = self.retention_days if retention_days is None else max(1, int(retention_days))
        now = int(now_ts if now_ts is not None else time.time())
        return now - days * 86400

    def purge_expired_turns(
        self,
        *,
        retention_days: int | None = None,
        now_ts: int | None = None,
    ) -> int:
        cutoff = self._cutoff_ts(retention_days=retention_days, now_ts=now_ts)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM turns WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount)

    def get_recent_history_messages(
        self,
        member_id: str,
        *,
        limit_turns: int = 6,
    ) -> list[dict[str, str]]:
        """Load recent non-expired turns for a member as chronological chat messages."""
        cutoff = self._cutoff_ts()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_text, assistant_text
                FROM turns
                WHERE member_id = ? AND created_at >= ?
                  AND route NOT LIKE 'instant:%'
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (member_id, cutoff, max(1, int(limit_turns))),
            ).fetchall()
        messages: list[dict[str, str]] = []
        for row in reversed(rows):
            messages.append({"role": "user", "content": str(row["user_text"])})
            messages.append({"role": "assistant", "content": str(row["assistant_text"])})
        return messages

    def list_turns(
        self,
        *,
        member_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        cutoff = self._cutoff_ts()
        lim = max(1, min(200, int(limit)))
        with self._lock, self._connect() as conn:
            if member_id:
                rows = conn.execute(
                    """
                    SELECT t.*, COALESCE(m.display_name, t.member_id) AS member_name
                    FROM turns t
                    LEFT JOIN members m ON m.member_id = t.member_id
                    WHERE t.member_id = ? AND t.created_at >= ?
                    ORDER BY t.created_at DESC, t.id DESC
                    LIMIT ?
                    """,
                    (member_id, cutoff, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT t.*, COALESCE(m.display_name, t.member_id) AS member_name
                    FROM turns t
                    LEFT JOIN members m ON m.member_id = t.member_id
                    WHERE t.created_at >= ?
                    ORDER BY t.created_at DESC, t.id DESC
                    LIMIT ?
                    """,
                    (cutoff, lim),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "member_id": str(r["member_id"]),
                "member_name": str(r["member_name"]),
                "session_id": str(r["session_id"]),
                "device_name": str(r["device_name"]),
                "user_text": str(r["user_text"]),
                "assistant_text": str(r["assistant_text"]),
                "route": str(r["route"]),
                "asr_ms": int(r["asr_ms"]),
                "llm_ms": int(r["llm_ms"]),
                "total_ms": int(r["total_ms"]),
                "created_at": int(r["created_at"]),
            }
            for r in rows
        ]

    def clear_turns(self, member_id: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if member_id:
                cur = conn.execute("DELETE FROM turns WHERE member_id = ?", (member_id,))
            else:
                cur = conn.execute("DELETE FROM turns")
            return int(cur.rowcount)

    def stats(self) -> dict[str, Any]:
        cutoff = self._cutoff_ts()
        with self._lock, self._connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM turns WHERE created_at >= ?",
                (cutoff,),
            ).fetchone()[0]
            rows = conn.execute(
                """
                SELECT member_id, COUNT(*) AS cnt
                FROM turns
                WHERE created_at >= ?
                GROUP BY member_id
                """,
                (cutoff,),
            ).fetchall()
        return {
            "retention_days": self.retention_days,
            "total_turns": int(total),
            "per_member_counts": {str(r["member_id"]): int(r["cnt"]) for r in rows},
        }
