"""Local SQLite store for household member profiles and 30-day raw conversation history."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cn_search import (
    VALID_ALL_RESOURCE_SITES,
    VALID_CN_RESOURCE_SITES,
)
from .memory_policy import MEMORY_MODES, memory_mode
from .parent_workspace import normalize_policy_paths

VALID_ROLES = ("child", "parent", "guest")
VALID_PROPOSAL_KINDS = ("new_member", "member_pref", "family_memory")
VALID_UI_PROFILES = ("parent_pro", "child_easy", "hold_to_talk")
VALID_REASONING_DEPTHS = ("fast", "balanced", "deep")
VALID_OUTPUT_LENGTH_MODES = ("auto", "quick", "200", "400")
VALID_TONE_STYLES = (
    "child_playful",
    "family_helper",
    "study_coach",
    "gentle_elegant",
    "pro_neutral",
    "polite_guest",
)


def _read_shadow(raw: str | None) -> dict[str, Any] | None:
    """An unreadable optional observation must not hide the host routing log."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) and data.get("version") == "xacr-rules-v1" else None


def default_tone_style_for_member(member_id: str, role: str, display_name: str = "") -> str:
    """Choose a role-appropriate default conversation tone preset for each household member."""
    if role == "child":
        return "child_playful"
    if role == "guest":
        return "polite_guest"
    low_id = (member_id or "").strip().lower()
    if low_id == "mom" or "妈" in (display_name or ""):
        return "family_helper"
    return "pro_neutral"


def default_ai_prefs_for_member(member_id: str, role: str, display_name: str = "") -> dict[str, Any]:
    """Choose sensible per-member inference, length, tone, resource-region, child-safe, and site defaults."""
    low_id = (member_id or "").strip().lower()
    is_mom = low_id == "mom" or "妈" in (display_name or "")
    tone_style = default_tone_style_for_member(member_id, role, display_name)
    if role == "child":
        sites = ["bilibili", "cctv", "kepuchina", "baike"]
        return {
            "max_record_s": 20,
            "max_input_chars": 240,
            "reasoning_depth": "balanced",
            "output_length_mode": "auto",
            "tone_style": tone_style,
            "custom_tone_note": "",
            "web_search_enabled": False,
            "recommend_links_enabled": False,
            "cn_resources_enabled": True,
            "overseas_resources_enabled": False,
            "child_safe_filter_enabled": True,
            "resource_sites": list(sites),
            "cn_video_sites": [s for s in sites if s in VALID_CN_RESOURCE_SITES],
        }
    if role == "parent":
        sites = ["bilibili", "cctv", "kepuchina", "baike", "zhihu", "xigua"]
        return {
            "max_record_s": 60 if is_mom else 45,
            "max_input_chars": 900 if is_mom else 800,
            "reasoning_depth": "deep" if is_mom else "balanced",
            "output_length_mode": "auto",
            "tone_style": tone_style,
            "custom_tone_note": "",
            "web_search_enabled": True,
            "recommend_links_enabled": True,
            "cn_resources_enabled": True,
            "overseas_resources_enabled": False,
            "child_safe_filter_enabled": False,
            "resource_sites": list(sites),
            "cn_video_sites": [s for s in sites if s in VALID_CN_RESOURCE_SITES],
        }
    sites = ["bilibili", "cctv", "baike"]
    return {
        "max_record_s": 30,
        "max_input_chars": 400,
        "reasoning_depth": "fast",
        "output_length_mode": "auto",
        "tone_style": tone_style,
        "custom_tone_note": "",
        "web_search_enabled": False,
        "recommend_links_enabled": False,
        "cn_resources_enabled": True,
        "overseas_resources_enabled": False,
        "child_safe_filter_enabled": False,
        "resource_sites": list(sites),
        "cn_video_sites": [s for s in sites if s in VALID_CN_RESOURCE_SITES],
    }


def sanitize_ai_prefs(raw: Any, *, member_id: str, role: str, display_name: str = "") -> dict[str, Any]:
    """Validate and clamp per-member AI reasoning, output-length, resource-policy & site preferences."""
    base = default_ai_prefs_for_member(member_id, role, display_name)
    if isinstance(raw, str):
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {}
    elif isinstance(raw, dict):
        data = raw
    else:
        data = {}

    try:
        max_record_s = int(data.get("max_record_s", base["max_record_s"]))
    except (TypeError, ValueError):
        max_record_s = base["max_record_s"]
    max_record_s = max(15, min(90, max_record_s))

    try:
        max_input_chars = int(data.get("max_input_chars", base["max_input_chars"]))
    except (TypeError, ValueError):
        max_input_chars = base["max_input_chars"]
    max_input_chars = max(120, min(1500, max_input_chars))

    depth = str(data.get("reasoning_depth", base["reasoning_depth"])).strip().lower()
    if depth not in VALID_REASONING_DEPTHS:
        depth = base["reasoning_depth"]

    out_len = str(data.get("output_length_mode", base["output_length_mode"])).strip().lower()
    if out_len not in VALID_OUTPUT_LENGTH_MODES:
        out_len = base["output_length_mode"]

    tone_style = str(data.get("tone_style", base["tone_style"])).strip().lower()
    if tone_style not in VALID_TONE_STYLES:
        tone_style = base["tone_style"]
    raw_tone_note = data.get("custom_tone_note", base["custom_tone_note"])
    custom_tone_note = re.sub(r"[\r\n\t]+", " ", str(raw_tone_note or "")).strip()[:120]

    web_search = bool(data.get("web_search_enabled", base["web_search_enabled"]))
    rec_links = bool(data.get("recommend_links_enabled", base["recommend_links_enabled"]))
    cn_res = bool(data.get("cn_resources_enabled", base["cn_resources_enabled"]))
    overseas_res = bool(data.get("overseas_resources_enabled", base["overseas_resources_enabled"]))
    child_safe = bool(data.get("child_safe_filter_enabled", base["child_safe_filter_enabled"]))

    raw_sites = data.get("resource_sites")
    if raw_sites is None:
        raw_sites = data.get("cn_video_sites", base["resource_sites"])
    if isinstance(raw_sites, list):
        # Preserve order, deduplicate, keep only known catalog site ids
        seen: set[str] = set()
        sites: list[str] = []
        for x in raw_sites:
            sid = str(x).strip().lower()
            if sid in VALID_ALL_RESOURCE_SITES and sid not in seen:
                seen.add(sid)
                sites.append(sid)
    else:
        sites = list(base["resource_sites"])

    cn_sites = [s for s in sites if s in VALID_CN_RESOURCE_SITES]
    return {
        "memory_mode": memory_mode(data.get("memory_mode"), role),
        "max_record_s": max_record_s,
        "max_input_chars": max_input_chars,
        "reasoning_depth": depth,
        "output_length_mode": out_len,
        "tone_style": tone_style,
        "custom_tone_note": custom_tone_note,
        "web_search_enabled": web_search,
        "recommend_links_enabled": rec_links,
        "cn_resources_enabled": cn_res,
        "overseas_resources_enabled": overseas_res,
        "child_safe_filter_enabled": child_safe,
        "resource_sites": sites,
        "cn_video_sites": cn_sites,
    }


def default_ui_profile_for_member(member_id: str, role: str, display_name: str = "") -> str:
    """Choose the best default interaction UI profile for each household member."""
    if role == "child":
        return "child_easy"
    if role == "guest":
        return "hold_to_talk"
    low_id = (member_id or "").strip().lower()
    if low_id == "mom" or "妈" in (display_name or ""):
        return "hold_to_talk"
    return "parent_pro"


def default_agent_policy_for_role(role: str) -> dict[str, Any]:
    """Return safe default agent workspace policy (write_paths ALWAYS empty by default)."""
    if role == "parent":
        return {"read_paths": [], "write_paths": [], "allow_node_tasks": True}
    return {"read_paths": [], "write_paths": [], "allow_node_tasks": False}


def sanitize_agent_policy(raw: Any, *, role: str) -> dict[str, Any]:
    """Enforce role boundary: non-parent members ALWAYS have empty permissions."""
    if role != "parent":
        return default_agent_policy_for_role(role)
    if isinstance(raw, str):
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {}
    elif isinstance(raw, dict):
        data = raw
    else:
        data = {}
    return {
        "read_paths": normalize_policy_paths(data.get("read_paths", [])),
        "write_paths": normalize_policy_paths(data.get("write_paths", [])),
        "allow_node_tasks": bool(data.get("allow_node_tasks", True)),
    }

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
    tts_voice: str = ""
    avatar_id: str = ""
    ui_profile: str = ""
    agent_policy: dict[str, Any] | None = None
    ai_prefs: dict[str, Any] | None = None

    def effective_ui_profile(self) -> str:
        if self.ui_profile in VALID_UI_PROFILES:
            return self.ui_profile
        return default_ui_profile_for_member(self.member_id, self.role, self.display_name)

    def effective_agent_policy(self) -> dict[str, Any]:
        return sanitize_agent_policy(self.agent_policy, role=self.role)

    def effective_ai_prefs(self) -> dict[str, Any]:
        return sanitize_ai_prefs(
            self.ai_prefs,
            member_id=self.member_id,
            role=self.role,
            display_name=self.display_name,
        )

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
            "tts_voice": self.tts_voice or self.voice_pref,
            "avatar_id": self.avatar_id,
            "ui_profile": self.effective_ui_profile(),
            "agent_policy": self.effective_agent_policy(),
            "ai_prefs": self.effective_ai_prefs(),
        }


@dataclass(frozen=True)
class ProposalRecord:
    id: int
    member_id: str
    kind: str  # "new_member" | "member_pref" | "family_memory"
    title: str
    payload: dict[str, Any]
    reason: str
    status: str  # "pending" | "approved" | "rejected"
    created_at: int
    resolved_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "member_id": self.member_id,
            "kind": self.kind,
            "title": self.title,
            "payload": self.payload,
            "reason": self.reason,
            "status": self.status,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
        }


class HouseholdStore:
    """Thread-safe local SQLite store for family members and 30-day raw text turns.

    Audio bytes are never persisted here; only text turns, route metadata, and timestamps
    are stored, with automatic expiration after `retention_days` (default 30 days).
    """

    def __init__(self, db_path: Path, *, retention_days: int = 30) -> None:
        self.db_path = Path(db_path)
        self.retention_days = min(30, max(1, int(retention_days)))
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

                CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    member_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at INTEGER NOT NULL,
                    resolved_at INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_proposals_status_created
                    ON proposals (status, created_at DESC);

                CREATE TABLE IF NOT EXISTS face_templates (
                    member_id TEXT PRIMARY KEY,
                    revision TEXT NOT NULL,
                    sealed BLOB NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voiceprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    member_id TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_voiceprints_member
                    ON voiceprints (member_id);

                CREATE TABLE IF NOT EXISTS agent_ops (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    member_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL,
                    args_summary TEXT NOT NULL DEFAULT '',
                    result_summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ok',
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    ab_synced INTEGER NOT NULL DEFAULT 0,
                    ab_key TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_ops_member_created
                    ON agent_ops (member_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_retry (
                    skill TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    until_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_daily (
                    day INTEGER NOT NULL,
                    skill TEXT NOT NULL,
                    audience TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    independent INTEGER NOT NULL,
                    asks INTEGER NOT NULL,
                    assisted INTEGER NOT NULL,
                    PRIMARY KEY(day,skill,audience)
                );

                CREATE TABLE IF NOT EXISTS pedagogy_daily (
                    day INTEGER NOT NULL,
                    audience TEXT NOT NULL,
                    turns INTEGER NOT NULL DEFAULT 0,
                    direct_answer_requests INTEGER NOT NULL DEFAULT 0,
                    autonomous_attempts INTEGER NOT NULL DEFAULT 0,
                    hints_given INTEGER NOT NULL DEFAULT 0,
                    budget_exhausted INTEGER NOT NULL DEFAULT 0,
                    affective_input_flags INTEGER NOT NULL DEFAULT 0,
                    affective_output_flags INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(day,audience)
                );

                CREATE TABLE IF NOT EXISTS vision_lens_stats (
                    scene_type TEXT NOT NULL,
                    lens_combo TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    fail_count INTEGER NOT NULL DEFAULT 0,
                    total_elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    avg_elapsed_ms REAL NOT NULL DEFAULT 0.0,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (scene_type, lens_combo)
                );

                CREATE TABLE IF NOT EXISTS game_memories (
                    member_id TEXT NOT NULL,
                    game_id TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'note',
                    content TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (member_id, game_id, mem_key)
                );
                CREATE INDEX IF NOT EXISTS idx_game_memories_lookup
                    ON game_memories(member_id, game_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS routing_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    member_id TEXT NOT NULL,
                    member_role TEXT NOT NULL DEFAULT 'child',
                    user_text TEXT NOT NULL,
                    policy_mode TEXT NOT NULL DEFAULT 'auto',
                    proposed_tier TEXT NOT NULL DEFAULT 'fast_2b',
                    resolved_backend TEXT NOT NULL DEFAULT 'fast_2b',
                    resolved_model TEXT NOT NULL DEFAULT '',
                    guardrail_reason TEXT NOT NULL DEFAULT '',
                    handoff_brief TEXT NOT NULL DEFAULT '',
                    fast_elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    deep_elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    final_source TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_routing_logs_created
                    ON routing_logs (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_routing_logs_member_created
                    ON routing_logs (member_id, created_at DESC);
                """
            )
            # Idempotent migration: add per-member TTS voice + embodied avatar columns if missing.
            member_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(members)").fetchall()}
            if "tts_voice" not in member_cols:
                conn.execute("ALTER TABLE members ADD COLUMN tts_voice TEXT NOT NULL DEFAULT ''")
                # Carry over any legacy voice_pref values saved before this feature.
                conn.execute(
                    "UPDATE members SET tts_voice = voice_pref WHERE tts_voice = '' AND voice_pref != ''"
                )
            if "avatar_id" not in member_cols:
                conn.execute("ALTER TABLE members ADD COLUMN avatar_id TEXT NOT NULL DEFAULT ''")
            if "ui_profile" not in member_cols:
                conn.execute("ALTER TABLE members ADD COLUMN ui_profile TEXT NOT NULL DEFAULT ''")
            if "agent_policy_json" not in member_cols:
                conn.execute("ALTER TABLE members ADD COLUMN agent_policy_json TEXT NOT NULL DEFAULT ''")
            if "ai_prefs_json" not in member_cols:
                conn.execute("ALTER TABLE members ADD COLUMN ai_prefs_json TEXT NOT NULL DEFAULT ''")
            # Idempotent migration: add outcome/verifier feedback columns on routing_logs.
            rl_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(routing_logs)").fetchall()}
            if "shadow_json" not in rl_cols:
                conn.execute("ALTER TABLE routing_logs ADD COLUMN shadow_json TEXT")
            if "feedback_label" not in rl_cols:
                conn.execute("ALTER TABLE routing_logs ADD COLUMN feedback_label TEXT NOT NULL DEFAULT ''")
            if "feedback_note" not in rl_cols:
                conn.execute("ALTER TABLE routing_logs ADD COLUMN feedback_note TEXT NOT NULL DEFAULT ''")
            if "interrupted" not in rl_cols:
                conn.execute("ALTER TABLE routing_logs ADD COLUMN interrupted INTEGER NOT NULL DEFAULT 0")
            if "feedback_at" not in rl_cols:
                conn.execute("ALTER TABLE routing_logs ADD COLUMN feedback_at INTEGER NOT NULL DEFAULT 0")
            # Idempotent migration: add per-turn feedback rating & model columns on turns.
            turn_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
            if "feedback_rating" not in turn_cols:
                conn.execute("ALTER TABLE turns ADD COLUMN feedback_rating INTEGER NOT NULL DEFAULT 0")
            if "feedback_note" not in turn_cols:
                conn.execute("ALTER TABLE turns ADD COLUMN feedback_note TEXT NOT NULL DEFAULT ''")
            # Idempotent migration: RUA-SFT inspired per-step quality & train_worth columns on agent_ops.
            op_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(agent_ops)").fetchall()}
            if "step_quality" not in op_cols:
                conn.execute("ALTER TABLE agent_ops ADD COLUMN step_quality TEXT NOT NULL DEFAULT 'valid_tool'")
            if "train_worth" not in op_cols:
                conn.execute("ALTER TABLE agent_ops ADD COLUMN train_worth INTEGER NOT NULL DEFAULT 1")
            if "recovery_hint" not in op_cols:
                conn.execute("ALTER TABLE agent_ops ADD COLUMN recovery_hint TEXT NOT NULL DEFAULT ''")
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
        role = str(row["role"])
        mid = str(row["member_id"])
        dname = str(row["display_name"])
        raw_policy = str(row["agent_policy_json"] or "") if "agent_policy_json" in row.keys() else ""
        raw_ai = str(row["ai_prefs_json"] or "") if "ai_prefs_json" in row.keys() else ""
        return MemberProfile(
            member_id=mid,
            display_name=dname,
            role=role,
            avatar_emoji=str(row["avatar_emoji"]),
            memory_scope=str(row["memory_scope"]),
            voice_pref=str(row["voice_pref"] or ""),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            tts_voice=str(row["tts_voice"] or "") if "tts_voice" in row.keys() else "",
            avatar_id=str(row["avatar_id"] or "") if "avatar_id" in row.keys() else "",
            ui_profile=str(row["ui_profile"] or "") if "ui_profile" in row.keys() else "",
            agent_policy=sanitize_agent_policy(raw_policy, role=role),
            ai_prefs=sanitize_ai_prefs(raw_ai, member_id=mid, role=role, display_name=dname),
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

    def set_member_preferences(
        self,
        member_id: str,
        *,
        tts_voice: str | None = None,
        avatar_id: str | None = None,
        ui_profile: str | None = None,
    ) -> MemberProfile | None:
        """Persist a member's TTS voice, embodied avatar, and/or UI interaction profile."""
        sets: list[str] = []
        params: list[Any] = []
        if tts_voice is not None:
            clean_voice = tts_voice.strip()[:32]
            sets += ["tts_voice = ?", "voice_pref = ?"]
            params += [clean_voice, clean_voice]
        if avatar_id is not None:
            sets.append("avatar_id = ?")
            params.append(avatar_id.strip()[:32])
        if ui_profile is not None:
            clean_ui = ui_profile.strip().lower()
            if clean_ui not in VALID_UI_PROFILES:
                raise ValueError(f"Unsupported ui_profile: {ui_profile}")
            sets.append("ui_profile = ?")
            params.append(clean_ui)
        with self._lock, self._connect() as conn:
            if sets:
                sets.append("updated_at = ?")
                params += [int(time.time()), member_id]
                conn.execute(
                    f"UPDATE members SET {', '.join(sets)} WHERE member_id = ?",
                    tuple(params),
                )
            row = conn.execute("SELECT * FROM members WHERE member_id = ?", (member_id,)).fetchone()
            return self._row_to_member(row) if row else None

    def set_member_agent_policy(
        self,
        member_id: str,
        *,
        read_paths: Any = None,
        write_paths: Any = None,
        allow_node_tasks: bool | None = None,
    ) -> MemberProfile | None:
        """Update parent-only host workspace read/write whitelist and node-task inspection permission."""
        member = self.get_member(member_id)
        if member is None:
            return None
        if member.role != "parent":
            raise PermissionError("仅家长角色可以配置 Agent 文件与电脑端节点权限")
        cur = member.effective_agent_policy()
        next_policy = sanitize_agent_policy(
            {
                "read_paths": cur["read_paths"] if read_paths is None else read_paths,
                "write_paths": cur["write_paths"] if write_paths is None else write_paths,
                "allow_node_tasks": cur["allow_node_tasks"] if allow_node_tasks is None else bool(allow_node_tasks),
            },
            role="parent",
        )
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE members SET agent_policy_json = ?, updated_at = ? WHERE member_id = ?",
                (json.dumps(next_policy, ensure_ascii=False), now, member_id),
            )
            row = conn.execute("SELECT * FROM members WHERE member_id = ?", (member_id,)).fetchone()
            return self._row_to_member(row) if row else None

    def set_member_ai_prefs(self, member_id: str, patch: dict[str, Any]) -> MemberProfile | None:
        """Persist per-member input-length, reasoning-depth, web-search, and CN-video preferences."""
        member = self.get_member(member_id)
        if member is None:
            return None
        cur = member.effective_ai_prefs()
        merged = dict(cur)
        if patch.get("memory_mode") in MEMORY_MODES:
            merged["memory_mode"] = patch["memory_mode"]
        for key in (
            "max_record_s",
            "max_input_chars",
            "reasoning_depth",
            "output_length_mode",
            "tone_style",
            "custom_tone_note",
            "web_search_enabled",
            "recommend_links_enabled",
            "cn_resources_enabled",
            "overseas_resources_enabled",
            "child_safe_filter_enabled",
            "resource_sites",
            "cn_video_sites",
        ):
            if key in patch and patch[key] is not None:
                merged[key] = patch[key]
        if "cn_video_sites" in patch and patch["cn_video_sites"] is not None and "resource_sites" not in patch:
            merged["resource_sites"] = patch["cn_video_sites"]
        clean = sanitize_ai_prefs(
            merged,
            member_id=member.member_id,
            role=member.role,
            display_name=member.display_name,
        )
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE members SET ai_prefs_json = ?, updated_at = ? WHERE member_id = ?",
                (json.dumps(clean, ensure_ascii=False), now, member_id),
            )
            row = conn.execute("SELECT * FROM members WHERE member_id = ?", (member_id,)).fetchone()
            return self._row_to_member(row) if row else None

    def delete_member(self, member_id: str) -> tuple[bool, str]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM members").fetchone()[0]
            if total <= 1:
                return False, "至少需要保留一位家庭成员"
            cur = conn.execute("DELETE FROM members WHERE member_id = ?", (member_id,))
            if cur.rowcount == 0:
                return False, "未找到该成员"
            conn.execute("DELETE FROM face_templates WHERE member_id = ?", (member_id,))
            conn.execute("DELETE FROM turns WHERE member_id = ?", (member_id,))
            conn.execute("DELETE FROM voiceprints WHERE member_id = ?", (member_id,))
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
            conn.execute("DELETE FROM skill_retry WHERE until_ts <= ?", (int(time.time()),))
            conn.execute("DELETE FROM skill_daily WHERE day <= ?", (cutoff // 86400,))
            # Legacy audit summaries and suggestions may also contain conversation text.
            conn.execute("DELETE FROM routing_logs WHERE created_at < ?", (cutoff,))
            conn.execute("DELETE FROM agent_ops WHERE created_at < ?", (cutoff,))
            conn.execute("DELETE FROM proposals WHERE created_at < ?", (cutoff,))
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
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        cutoff = self._cutoff_ts()
        lim = max(1, min(200, int(limit)))
        clauses = ["t.created_at >= ?"]
        params: list[Any] = [cutoff]
        if member_id:
            clauses.append("t.member_id = ?")
            params.append(member_id)
        if before_id is not None and int(before_id) > 0:
            clauses.append("t.id < ?")
            params.append(int(before_id))
        where_sql = " AND ".join(clauses)
        params.append(lim)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT t.*, COALESCE(m.display_name, t.member_id) AS member_name
                FROM turns t
                LEFT JOIN members m ON m.member_id = t.member_id
                WHERE {where_sql}
                ORDER BY t.id DESC
                LIMIT ?
                """,
                tuple(params),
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
                "feedback_rating": int(r["feedback_rating"]) if "feedback_rating" in r.keys() else 0,
                "feedback_note": str(r["feedback_note"]) if "feedback_note" in r.keys() else "",
            }
            for r in rows
        ]

    def rate_turn(self, turn_id: int, rating: int, note: str = "") -> bool:
        """Persist user thumbs-up (+1), neutral (0), or needs-improvement (-1) rating for a turn."""
        clamped = 1 if int(rating) > 0 else (-1 if int(rating) < 0 else 0)
        clean_note = (note or "").strip()[:160]
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE turns SET feedback_rating = ?, feedback_note = ? WHERE id = ?",
                (clamped, clean_note, int(turn_id)),
            )
            return cur.rowcount > 0

    def delete_turn(self, turn_id: int) -> dict[str, Any] | None:
        """Delete a single turn by ID and return its previous payload so caller can sync session history."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM turns WHERE id = ?", (int(turn_id),)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM turns WHERE id = ?", (int(turn_id),))
            return dict(row)

    def clear_turns(self, member_id: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if member_id:
                cur = conn.execute("DELETE FROM turns WHERE member_id = ?", (member_id,))
            else:
                cur = conn.execute("DELETE FROM turns")
            return int(cur.rowcount)

    def stats(self, member_id: str | None = None) -> dict[str, Any]:
        cutoff = self._cutoff_ts()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT member_id, COUNT(*) AS cnt
                FROM turns
                WHERE created_at >= ? AND (? IS NULL OR member_id = ?)
                GROUP BY member_id
                """,
                (cutoff, member_id, member_id),
            ).fetchall()
        total = sum(int(row["cnt"]) for row in rows)
        return {
            "retention_days": self.retention_days,
            "total_turns": int(total),
            "per_member_counts": {str(r["member_id"]): int(r["cnt"]) for r in rows},
        }

    @staticmethod
    def _row_to_proposal(row: sqlite3.Row) -> ProposalRecord:
        try:
            payload = json.loads(str(row["payload_json"] or "{}"))
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}
        return ProposalRecord(
            id=int(row["id"]),
            member_id=str(row["member_id"]),
            kind=str(row["kind"]),
            title=str(row["title"]),
            payload=payload,
            reason=str(row["reason"] or ""),
            status=str(row["status"]),
            created_at=int(row["created_at"]),
            resolved_at=int(row["resolved_at"] or 0),
        )

    def create_proposal(
        self,
        *,
        member_id: str,
        kind: str,
        title: str,
        payload: dict[str, Any],
        reason: str = "",
    ) -> ProposalRecord:
        clean_kind = kind if kind in VALID_PROPOSAL_KINDS else "family_memory"
        clean_title = (title or "").strip()[:80]
        if not clean_title:
            raise ValueError("proposal title is required")
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO proposals (member_id, kind, title, payload_json, reason, status, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, 0)
                """,
                (
                    member_id,
                    clean_kind,
                    clean_title,
                    json.dumps(payload or {}, ensure_ascii=False),
                    (reason or "").strip()[:160],
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_proposal(row)

    def list_proposals(self, *, status: str | None = "pending", limit: int = 20) -> list[ProposalRecord]:
        lim = max(1, min(100, int(limit)))
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM proposals WHERE status = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                    (status, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM proposals ORDER BY created_at DESC, id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [self._row_to_proposal(r) for r in rows]

    def get_proposal(self, proposal_id: int) -> ProposalRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (int(proposal_id),)).fetchone()
            return self._row_to_proposal(row) if row else None

    def resolve_proposal(self, proposal_id: int, decision: str) -> ProposalRecord | None:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be approved or rejected")
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE proposals SET status = ?, resolved_at = ? WHERE id = ? AND status = 'pending'",
                (decision, now, int(proposal_id)),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (int(proposal_id),)).fetchone()
            return self._row_to_proposal(row) if row else None

    def add_voiceprint(self, member_id: str, embedding: list[float]) -> int:
        if not embedding:
            raise ValueError("embedding must be non-empty")
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO voiceprints (member_id, dim, embedding_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (member_id, len(embedding), json.dumps(embedding), now),
            )
            return int(cur.lastrowid)

    def list_voiceprints(self, member_id: str | None = None) -> dict[str, list[list[float]]]:
        with self._lock, self._connect() as conn:
            if member_id:
                rows = conn.execute(
                    "SELECT member_id, embedding_json FROM voiceprints WHERE member_id = ? ORDER BY id ASC",
                    (member_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT member_id, embedding_json FROM voiceprints ORDER BY member_id ASC, id ASC"
                ).fetchall()
        out: dict[str, list[list[float]]] = {}
        for r in rows:
            try:
                vec = json.loads(str(r["embedding_json"]))
                if isinstance(vec, list) and vec:
                    out.setdefault(str(r["member_id"]), []).append([float(x) for x in vec])
            except Exception:
                continue
        return out

    def voiceprint_counts(self) -> dict[str, int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT member_id, COUNT(*) AS cnt FROM voiceprints GROUP BY member_id"
            ).fetchall()
        return {str(r["member_id"]): int(r["cnt"]) for r in rows}

    def clear_voiceprints(self, member_id: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if member_id:
                cur = conn.execute("DELETE FROM voiceprints WHERE member_id = ?", (member_id,))
            else:
                cur = conn.execute("DELETE FROM voiceprints")
            return int(cur.rowcount)

    def record_agent_op(
        self,
        *,
        member_id: str,
        session_id: str,
        backend: str,
        model: str,
        tool_name: str,
        args_summary: str,
        result_summary: str,
        status: str = "ok",
        elapsed_ms: int = 0,
        ab_synced: bool = False,
        ab_key: str = "",
        step_quality: str = "valid_tool",
        train_worth: int = 1,
        recovery_hint: str = "",
    ) -> int:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_ops (
                    member_id, session_id, backend, model, tool_name,
                    args_summary, result_summary, status, elapsed_ms,
                    ab_synced, ab_key, step_quality, train_worth, recovery_hint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    member_id,
                    session_id,
                    backend[:32],
                    (model or "")[:64],
                    tool_name[:48],
                    (args_summary or "")[:300],
                    (result_summary or "")[:400],
                    status[:24],
                    int(elapsed_ms),
                    1 if ab_synced else 0,
                    (ab_key or "")[:120],
                    (step_quality or "valid_tool")[:32],
                    1 if train_worth else 0,
                    (recovery_hint or "")[:240],
                    now,
                ),
            )
            return int(cur.lastrowid)

    def mark_agent_op_synced(self, op_id: int, ab_key: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE agent_ops SET ab_synced = 1, ab_key = ? WHERE id = ?",
                ((ab_key or "")[:120], int(op_id)),
            )

    def list_agent_ops(
        self,
        *,
        member_id: str | None = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        lim = max(1, min(200, int(limit)))
        with self._lock, self._connect() as conn:
            if member_id:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_ops
                    WHERE member_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (member_id, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_ops
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "member_id": str(r["member_id"]),
                "session_id": str(r["session_id"]),
                "backend": str(r["backend"]),
                "model": str(r["model"]),
                "tool_name": str(r["tool_name"]),
                "args_summary": str(r["args_summary"]),
                "result_summary": str(r["result_summary"]),
                "status": str(r["status"]),
                "elapsed_ms": int(r["elapsed_ms"]),
                "step_quality": str(r["step_quality"]) if "step_quality" in r.keys() else "valid_tool",
                "train_worth": int(r["train_worth"]) if "train_worth" in r.keys() else 1,
                "recovery_hint": str(r["recovery_hint"]) if "recovery_hint" in r.keys() else "",
                "ab_synced": bool(r["ab_synced"]),
                "ab_key": str(r["ab_key"]),
                "created_at": int(r["created_at"]),
            }
            for r in rows
        ]

    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def record_vision_lens_outcome(
        self,
        *,
        scene_type: str,
        lens_combo: str,
        success: bool,
        elapsed_ms: int = 0,
    ) -> dict[str, Any]:
        """Record one objective visual-lens outcome to drive bounded RSI lens selection."""
        scene = (scene_type or "general_scene").strip()[:48]
        combo = (lens_combo or "bare").strip()[:64]
        ms = max(0, int(elapsed_ms))
        now = int(time.time())
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT success_count, fail_count, total_elapsed_ms FROM vision_lens_stats WHERE scene_type = ? AND lens_combo = ?",
                (scene, combo),
            ).fetchone()
            prev_ok = int(row["success_count"]) if row else 0
            prev_fail = int(row["fail_count"]) if row else 0
            prev_ms = int(row["total_elapsed_ms"]) if row else 0
            new_ok = prev_ok + (1 if success else 0)
            new_fail = prev_fail + (0 if success else 1)
            new_total_ms = prev_ms + ms
            total = max(1, new_ok + new_fail)
            avg_ms = round(new_total_ms / float(total), 1)
            conn.execute(
                """
                INSERT INTO vision_lens_stats (
                    scene_type, lens_combo, success_count, fail_count,
                    total_elapsed_ms, avg_elapsed_ms, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scene_type, lens_combo) DO UPDATE SET
                    success_count = excluded.success_count,
                    fail_count = excluded.fail_count,
                    total_elapsed_ms = excluded.total_elapsed_ms,
                    avg_elapsed_ms = excluded.avg_elapsed_ms,
                    updated_at = excluded.updated_at
                """,
                (scene, combo, new_ok, new_fail, new_total_ms, avg_ms, now),
            )
            return {
                "scene_type": scene,
                "lens_combo": combo,
                "success_count": new_ok,
                "fail_count": new_fail,
                "avg_elapsed_ms": avg_ms,
                "updated_at": now,
            }

    def list_vision_lens_stats(self, *, scene_type: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if scene_type:
                rows = conn.execute(
                    "SELECT * FROM vision_lens_stats WHERE scene_type = ? ORDER BY updated_at DESC",
                    (scene_type.strip()[:48],),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM vision_lens_stats ORDER BY scene_type ASC, updated_at DESC"
                ).fetchall()
        return [
            {
                "scene_type": str(r["scene_type"]),
                "lens_combo": str(r["lens_combo"]),
                "success_count": int(r["success_count"]),
                "fail_count": int(r["fail_count"]),
                "total_elapsed_ms": int(r["total_elapsed_ms"]),
                "avg_elapsed_ms": float(r["avg_elapsed_ms"]),
                "updated_at": int(r["updated_at"]),
            }
            for r in rows
        ]

    def save_game_memory(
        self,
        *,
        member_id: str,
        game_id: str,
        mem_key: str,
        content: str,
        category: str = "note",
        max_entries_per_game: int = 40,
    ) -> dict[str, Any]:
        mid = str(member_id or "child").strip()[:32] or "child"
        gid = str(game_id or "").strip().lower()[:32]
        mkey = str(mem_key or "").strip()[:64]
        cat = str(category or "note").strip().lower()[:24] or "note"
        txt = str(content or "").strip()[:320]
        if not gid or not mkey or not txt:
            raise ValueError("game_id, mem_key, and content are required")
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO game_memories (member_id, game_id, mem_key, category, content, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(member_id, game_id, mem_key) DO UPDATE SET
                    category = excluded.category,
                    content = excluded.content,
                    updated_at = excluded.updated_at
                """,
                (mid, gid, mkey, cat, txt, now),
            )
            # Keep per-(member, game) memory bounded so old noise drops cleanly.
            conn.execute(
                """
                DELETE FROM game_memories
                WHERE member_id = ? AND game_id = ?
                  AND mem_key NOT IN (
                      SELECT mem_key FROM game_memories
                      WHERE member_id = ? AND game_id = ?
                      ORDER BY updated_at DESC
                      LIMIT ?
                  )
                """,
                (mid, gid, mid, gid, max(5, int(max_entries_per_game))),
            )
        return {
            "member_id": mid,
            "game_id": gid,
            "mem_key": mkey,
            "category": cat,
            "content": txt,
            "updated_at": now,
        }

    def list_game_memories(
        self,
        *,
        member_id: str,
        game_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        mid = str(member_id or "child").strip()[:32] or "child"
        gid = str(game_id or "").strip().lower()[:32]
        lim = max(1, min(50, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT member_id, game_id, mem_key, category, content, updated_at
                FROM game_memories
                WHERE member_id = ? AND game_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (mid, gid, lim),
            ).fetchall()
        return [
            {
                "member_id": str(r["member_id"]),
                "game_id": str(r["game_id"]),
                "mem_key": str(r["mem_key"]),
                "category": str(r["category"]),
                "content": str(r["content"]),
                "updated_at": int(r["updated_at"]),
            }
            for r in rows
        ]

    def delete_game_memory(self, *, member_id: str, game_id: str, mem_key: str) -> bool:
        mid = str(member_id or "child").strip()[:32] or "child"
        gid = str(game_id or "").strip().lower()[:32]
        mkey = str(mem_key or "").strip()[:64]
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM game_memories WHERE member_id = ? AND game_id = ? AND mem_key = ?",
                (mid, gid, mkey),
            )
            return cur.rowcount > 0

    def get_home_location(self) -> tuple[str, float | None, float | None]:
        city = self.get_setting("home_city", "").strip()
        lat_raw = self.get_setting("home_lat", "").strip()
        lon_raw = self.get_setting("home_lon", "").strip()
        try:
            lat = float(lat_raw) if lat_raw else None
            lon = float(lon_raw) if lon_raw else None
        except ValueError:
            return city, None, None
        return city, lat, lon

    def set_home_location(self, city: str, lat: float, lon: float) -> None:
        self.set_setting("home_city", city.strip()[:40])
        self.set_setting("home_lat", f"{float(lat):.4f}")
        self.set_setting("home_lon", f"{float(lon):.4f}")

    def record_routing_log(
        self,
        *,
        session_id: str,
        member_id: str,
        member_role: str,
        user_text: str,
        policy_mode: str,
        proposed_tier: str,
        resolved_backend: str,
        resolved_model: str = "",
        guardrail_reason: str = "",
        handoff_brief: str = "",
        fast_elapsed_ms: int = 0,
        deep_elapsed_ms: int = 0,
        final_source: str = "",
        shadow: dict[str, Any] | None = None,
    ) -> int:
        """Persist one routing outcome and its optional shadow comparison atomically."""
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO routing_logs (
                    session_id, member_id, member_role, user_text,
                    policy_mode, proposed_tier, resolved_backend, resolved_model,
                    guardrail_reason, handoff_brief, fast_elapsed_ms, deep_elapsed_ms,
                    final_source, created_at, shadow_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (session_id or "")[:64],
                    (member_id or "child")[:64],
                    (member_role or "child")[:32],
                    (user_text or "")[:500],
                    (policy_mode or "auto")[:32],
                    (proposed_tier or "fast_2b")[:32],
                    (resolved_backend or "fast_2b")[:32],
                    (resolved_model or "")[:120],
                    (guardrail_reason or "")[:120],
                    (handoff_brief or "")[:300],
                    int(fast_elapsed_ms),
                    int(deep_elapsed_ms),
                    (final_source or "")[:64],
                    now,
                    json.dumps(shadow, separators=(",", ":")) if shadow is not None else None,
                ),
            )
            return int(cur.lastrowid)

    def list_routing_logs(
        self,
        *,
        member_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        lim = max(1, min(500, int(limit)))
        with self._lock, self._connect() as conn:
            if member_id:
                rows = conn.execute(
                    """
                    SELECT * FROM routing_logs
                    WHERE member_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (member_id, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM routing_logs
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "session_id": str(r["session_id"]),
                "member_id": str(r["member_id"]),
                "member_role": str(r["member_role"]),
                "user_text": str(r["user_text"]),
                "policy_mode": str(r["policy_mode"]),
                "proposed_tier": str(r["proposed_tier"]),
                "resolved_backend": str(r["resolved_backend"]),
                "resolved_model": str(r["resolved_model"]),
                "guardrail_reason": str(r["guardrail_reason"]),
                "handoff_brief": str(r["handoff_brief"]),
                "fast_elapsed_ms": int(r["fast_elapsed_ms"]),
                "deep_elapsed_ms": int(r["deep_elapsed_ms"]),
                "final_source": str(r["final_source"]),
                "shadow": _read_shadow(r["shadow_json"]),
                "feedback_label": str(r["feedback_label"] or ""),
                "feedback_note": str(r["feedback_note"] or ""),
                "interrupted": bool(r["interrupted"]),
                "feedback_at": int(r["feedback_at"] or 0),
                "created_at": int(r["created_at"]),
            }
            for r in rows
        ]

    VALID_ROUTING_FEEDBACK_LABELS = ("good", "too_slow", "wrong_tier", "bad_reply", "")

    def set_routing_feedback(self, log_id: int, *, label: str, note: str = "") -> bool:
        norm_label = (label or "").strip().lower()
        if norm_label not in self.VALID_ROUTING_FEEDBACK_LABELS:
            raise ValueError(f"Unsupported feedback label: {label}")
        now = int(time.time()) if norm_label else 0
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE routing_logs
                SET feedback_label = ?, feedback_note = ?, feedback_at = ?
                WHERE id = ?
                """,
                (norm_label, (note or "").strip()[:200], now, int(log_id)),
            )
            return cur.rowcount > 0

    def mark_routing_interrupted(self, log_id: int) -> bool:
        if not log_id:
            return False
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE routing_logs SET interrupted = 1 WHERE id = ?",
                (int(log_id),),
            )
            return cur.rowcount > 0

    def routing_feedback_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM routing_logs").fetchone()[0])
            interrupted = int(
                conn.execute("SELECT COUNT(*) FROM routing_logs WHERE interrupted = 1").fetchone()[0]
            )
            label_rows = conn.execute(
                "SELECT feedback_label, COUNT(*) AS cnt FROM routing_logs WHERE feedback_label != '' GROUP BY feedback_label"
            ).fetchall()
            tier_rows = conn.execute(
                "SELECT resolved_backend, COUNT(*) AS cnt FROM routing_logs GROUP BY resolved_backend"
            ).fetchall()
        return {
            "total": total,
            "interrupted": interrupted,
            "labels": {str(r["feedback_label"]): int(r["cnt"]) for r in label_rows},
            "backends": {str(r["resolved_backend"]): int(r["cnt"]) for r in tier_rows},
        }

    def record_skill(self, key: str, independent: bool, asked: bool, assisted: bool,
                     audience: str = "member") -> None:
        """Daily totals only. Never pass a member, task text, response or biometric data."""
        day = int(time.time()) // 86400
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO skill_daily VALUES(?,?,?,1,?,?,?) ON CONFLICT(day,skill,audience) "
                "DO UPDATE SET attempts=attempts+1, independent=independent+excluded.independent, "
                "asks=asks+excluded.asks, assisted=assisted+excluded.assisted",
                (day, key, audience, int(independent), int(asked), int(assisted)),
            )

    def skill_summary(self, audience: str = "member", days: int = 30) -> dict[str, Any]:
        """Use one denominator per skill version, including failed requests."""
        window = min(max(1, days), self.retention_days)
        today = int(time.time()) // 86400
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT skill,sum(attempts),sum(independent),sum(asks),sum(assisted) FROM skill_daily "
                "WHERE audience=? AND day BETWEEN ? AND ? GROUP BY skill ORDER BY skill",
                (audience, today-window+1, today),
            ).fetchall()
        totals = dict(attempts=0, independent=0, asks=0, assisted=0, repeat_asks=0, repeat_tasks=0)
        by_skill = {}
        for key, attempts, independent, asks, assisted in rows:
            values = dict(attempts=attempts, independent=independent, asks=asks, assisted=assisted,
                          repeat_asks=max(0, asks-1), repeat_tasks=max(0, attempts-1))
            by_skill[key] = values
            for field, n in values.items():
                totals[field] += n
        return dict(days=window, by_skill=by_skill, **totals,
                    independent_rate=totals["independent"]/totals["attempts"] if totals["attempts"] else None,
                    repeat_rate=totals["repeat_asks"]/totals["repeat_tasks"] if totals["repeat_tasks"] else None)

    def record_pedagogy_signal(
        self,
        *,
        audience: str = "child",
        direct_answer_request: bool = False,
        autonomous_attempt: bool = False,
        hint_given: bool = False,
        budget_exhausted: bool = False,
        affective_input_flag: bool = False,
        affective_output_flag: bool = False,
        turn_increment: int = 1,
    ) -> None:
        """Daily aggregate counts only. Never store chat text, member names, or biometric data."""
        day = int(time.time()) // 86400
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pedagogy_daily(
                    day, audience, turns, direct_answer_requests, autonomous_attempts,
                    hints_given, budget_exhausted, affective_input_flags, affective_output_flags
                ) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(day, audience) DO UPDATE SET
                    turns = turns + excluded.turns,
                    direct_answer_requests = direct_answer_requests + excluded.direct_answer_requests,
                    autonomous_attempts = autonomous_attempts + excluded.autonomous_attempts,
                    hints_given = hints_given + excluded.hints_given,
                    budget_exhausted = budget_exhausted + excluded.budget_exhausted,
                    affective_input_flags = affective_input_flags + excluded.affective_input_flags,
                    affective_output_flags = affective_output_flags + excluded.affective_output_flags
                """,
                (
                    day,
                    (audience or "child").strip().lower(),
                    max(0, int(turn_increment)),
                    int(bool(direct_answer_request)),
                    int(bool(autonomous_attempt)),
                    int(bool(hint_given)),
                    int(bool(budget_exhausted)),
                    int(bool(affective_input_flag)),
                    int(bool(affective_output_flag)),
                ),
            )

    def pedagogy_summary(self, *, audience: str = "child", days: int = 30) -> dict[str, Any]:
        """Return 30-day longitudinal child-development guardrail trends (aggregate counts only)."""
        from .pedagogy_guard import summarize_pedagogy_signals

        window = min(max(1, int(days)), self.retention_days)
        today = int(time.time()) // 86400
        aud = (audience or "child").strip().lower()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT day, audience, turns, direct_answer_requests, autonomous_attempts,
                       hints_given, budget_exhausted, affective_input_flags, affective_output_flags
                FROM pedagogy_daily
                WHERE audience = ? AND day BETWEEN ? AND ?
                ORDER BY day ASC
                """,
                (aud, today - window + 1, today),
            ).fetchall()
        records = [
            {
                "day": int(r[0]),
                "audience": str(r[1]),
                "turns": int(r[2]),
                "direct_answer_requests": int(r[3]),
                "autonomous_attempts": int(r[4]),
                "hints_given": int(r[5]),
                "budget_exhausted": int(r[6]),
                "affective_input_flags": int(r[7]),
                "affective_output_flags": int(r[8]),
            }
            for r in rows
        ]
        return summarize_pedagogy_signals(records, audience=aud, days=window, now_ts=int(time.time()))

    def claim_skill(self, key: str, owner: str) -> bool:
        """A single pending teacher per version, even across processes. Expire on crash."""
        now = int(time.time())
        with self._lock, self._connect() as conn:
            return conn.execute(
                "INSERT INTO skill_retry(skill,owner,until_ts) VALUES(?,?,?) ON CONFLICT(skill) "
                "DO UPDATE SET owner=excluded.owner,until_ts=excluded.until_ts WHERE skill_retry.until_ts<=?",
                (key, owner, now+120, now),
            ).rowcount == 1

    def finish_skill(self, key: str, owner: str, failed: bool) -> None:
        with self._lock, self._connect() as conn:
            if failed:
                conn.execute("UPDATE skill_retry SET until_ts=? WHERE skill=? AND owner=?",
                             (int(time.time())+60, key, owner))
            else:
                conn.execute("DELETE FROM skill_retry WHERE skill=? AND owner=?", (key, owner))
