"""Bi-temporal family memory (Graphiti-style) and Hindsight evidence-backed observation accumulator.

Pure, isolated module (Wave 1 W3). Enforces strict `family:*` scope isolation and never persists
model-generated free-text paraphrases.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .ab_bridge import is_valid_family_scope
from .memory_policy import RECALL_TOPIC, memory_mode

VALID_CATEGORIES = frozenset({"interest", "learning", "speech", "format"})
_DISALLOWED_EVIDENCE = re.compile(
    r"不|没|别(?:记|说|人|再)|他|她|同学|朋友|家人|如果|假如|地址|密码|电话|手机号|身份证"
)
_EXPLICIT_PREFIX = re.compile(r"^(?:请|请你|帮我|请帮我)?(?:记住|记下|记一下)[，,：: ]*")


@dataclass(frozen=True)
class BitemporalFact:
    fact_key: str
    member_scope: str
    category: str
    topic: str
    content: str
    t_valid_from: int
    t_valid_until: int | None
    t_recorded_at: int
    t_invalidated_at: int | None
    supersedes_key: str | None
    evidence_count: int
    evidence_hashes: tuple[str, ...]
    status: str  # "active" | "invalidated" | "withdrawn"


@dataclass(frozen=True)
class EvidenceVerdict:
    accepted: bool
    ready_for_promotion: bool
    distinct_count: int
    canonical_fact: str
    reason: str
    evidence_hashes: tuple[str, ...] = ()


class BitemporalFamilyMemory:
    """Bi-temporal SQLite store: contradictions invalidate prior edges without deleting history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS bitemporal_facts (
                    fact_key TEXT PRIMARY KEY,
                    member_scope TEXT NOT NULL,
                    category TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    t_valid_from INTEGER NOT NULL,
                    t_valid_until INTEGER,
                    t_recorded_at INTEGER NOT NULL,
                    t_invalidated_at INTEGER,
                    supersedes_key TEXT,
                    evidence_count INTEGER NOT NULL DEFAULT 1,
                    evidence_hashes_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'active'
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_bt_scope_status ON bitemporal_facts(member_scope, status)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_bt_scope_cat_topic ON bitemporal_facts(member_scope, category, topic)"
            )

    @staticmethod
    def _row_to_fact(row: tuple) -> BitemporalFact:
        return BitemporalFact(
            fact_key=str(row[0]),
            member_scope=str(row[1]),
            category=str(row[2]),
            topic=str(row[3]),
            content=str(row[4]),
            t_valid_from=int(row[5]),
            t_valid_until=int(row[6]) if row[6] is not None else None,
            t_recorded_at=int(row[7]),
            t_invalidated_at=int(row[8]) if row[8] is not None else None,
            supersedes_key=str(row[9]) if row[9] is not None else None,
            evidence_count=int(row[10]),
            evidence_hashes=tuple(json.loads(row[11])),
            status=str(row[12]),
        )

    def record_fact(
        self,
        *,
        scope: str,
        category: str,
        topic: str,
        content: str,
        t_valid_from: int | None = None,
        now: int | None = None,
        evidence_hashes: tuple[str, ...] | list[str] = (),
    ) -> tuple[bool, str]:
        """Record a new fact, invalidating (not deleting) any conflicting active edge."""
        clean_scope = (scope or "").strip()
        if not is_valid_family_scope(clean_scope):
            return False, "invalid_family_scope"
        if category not in VALID_CATEGORIES:
            return False, "invalid_category"
        clean_topic = (topic or "").strip()
        clean_content = (content or "").strip()
        if not clean_topic or not clean_content:
            return False, "empty_fact"

        ts_now = int(time.time()) if now is None else int(now)
        valid_from = ts_now if t_valid_from is None else int(t_valid_from)
        hashes = tuple(dict.fromkeys(str(h) for h in evidence_hashes if str(h).strip()))
        ev_count = max(1, len(hashes))

        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            # For speech pace, any prior active speech preference conflicts; otherwise same (category, topic).
            if category == "speech":
                prior = db.execute(
                    """
                    SELECT fact_key, content FROM bitemporal_facts
                    WHERE member_scope = ? AND category = 'speech' AND status = 'active'
                    ORDER BY t_recorded_at DESC LIMIT 1
                    """,
                    (clean_scope,),
                ).fetchone()
            else:
                prior = db.execute(
                    """
                    SELECT fact_key, content FROM bitemporal_facts
                    WHERE member_scope = ? AND category = ? AND topic = ? AND status = 'active'
                    ORDER BY t_recorded_at DESC LIMIT 1
                    """,
                    (clean_scope, category, clean_topic),
                ).fetchone()

            if prior and prior[1] == clean_content:
                return False, "duplicate_active_fact"

            supersedes_key = prior[0] if prior else None
            if supersedes_key:
                db.execute(
                    """
                    UPDATE bitemporal_facts
                    SET t_valid_until = ?, t_invalidated_at = ?, status = 'invalidated'
                    WHERE fact_key = ? AND status = 'active'
                    """,
                    (valid_from, ts_now, supersedes_key),
                )

            digest = hashlib.sha256(
                f"{clean_scope}|{category}|{clean_topic}|{clean_content}|{valid_from}|{ts_now}".encode("utf-8")
            ).hexdigest()[:12]
            fact_key = f"bt_{category}_{valid_from}_{digest}"
            db.execute(
                """
                INSERT INTO bitemporal_facts(
                    fact_key, member_scope, category, topic, content,
                    t_valid_from, t_valid_until, t_recorded_at, t_invalidated_at,
                    supersedes_key, evidence_count, evidence_hashes_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?, ?, 'active')
                """,
                (
                    fact_key,
                    clean_scope,
                    category,
                    clean_topic,
                    clean_content,
                    valid_from,
                    ts_now,
                    supersedes_key,
                    ev_count,
                    json.dumps(list(hashes)),
                ),
            )
        return True, fact_key

    def withdraw_fact(
        self,
        *,
        scope: str,
        category: str,
        topic: str,
        now: int | None = None,
    ) -> bool:
        """Close the validity window of an active fact without erasing historical records."""
        if not is_valid_family_scope(scope):
            return False
        ts_now = int(time.time()) if now is None else int(now)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            cur = db.execute(
                """
                UPDATE bitemporal_facts
                SET t_valid_until = ?, t_invalidated_at = ?, status = 'withdrawn'
                WHERE member_scope = ? AND category = ? AND topic = ? AND status = 'active'
                """,
                (ts_now, ts_now, scope, category, topic),
            )
            return cur.rowcount > 0

    def query_current(
        self,
        scope: str,
        *,
        category: str | None = None,
    ) -> list[BitemporalFact]:
        if not is_valid_family_scope(scope):
            return []
        sql = """
            SELECT fact_key, member_scope, category, topic, content,
                   t_valid_from, t_valid_until, t_recorded_at, t_invalidated_at,
                   supersedes_key, evidence_count, evidence_hashes_json, status
            FROM bitemporal_facts
            WHERE member_scope = ? AND status = 'active' AND t_valid_until IS NULL
        """
        params: list[object] = [scope]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY t_valid_from DESC, fact_key"
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            rows = db.execute(sql, params).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def query_as_of(
        self,
        scope: str,
        as_of_ts: int,
        *,
        category: str | None = None,
    ) -> list[BitemporalFact]:
        """Point-in-time query: returns facts valid at `as_of_ts` (`t_valid_from <= t < t_valid_until`)."""
        if not is_valid_family_scope(scope):
            return []
        sql = """
            SELECT fact_key, member_scope, category, topic, content,
                   t_valid_from, t_valid_until, t_recorded_at, t_invalidated_at,
                   supersedes_key, evidence_count, evidence_hashes_json, status
            FROM bitemporal_facts
            WHERE member_scope = ?
              AND t_valid_from <= ?
              AND (t_valid_until IS NULL OR t_valid_until > ?)
        """
        params: list[object] = [scope, int(as_of_ts), int(as_of_ts)]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY t_valid_from DESC, fact_key"
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            rows = db.execute(sql, params).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def growth_timeline(
        self,
        scope: str,
        *,
        category: str | None = None,
        limit: int | None = None,
    ) -> list[BitemporalFact]:
        """Return full chronological lineage (active + invalidated + withdrawn)."""
        if not is_valid_family_scope(scope):
            return []
        sql = """
            SELECT fact_key, member_scope, category, topic, content,
                   t_valid_from, t_valid_until, t_recorded_at, t_invalidated_at,
                   supersedes_key, evidence_count, evidence_hashes_json, status
            FROM bitemporal_facts
            WHERE member_scope = ?
        """
        params: list[object] = [scope]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY t_valid_from ASC, t_recorded_at ASC, fact_key"
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            rows = db.execute(sql, params).fetchall()
        facts = [self._row_to_fact(r) for r in rows]
        if limit is None:
            return facts
        capped = max(1, min(200, int(limit)))
        return facts[-capped:]


class EvidenceAccumulator:
    """Hindsight-style evidence counter: requires verbatim quotes + proof count before promotion."""

    def __init__(self, db_path: str | Path, *, min_distinct_evidence: int = 2) -> None:
        self.db_path = Path(db_path)
        self.min_distinct_evidence = max(1, int(min_distinct_evidence))
        self._init_schema()

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_observations (
                    member_scope TEXT NOT NULL,
                    category TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    quote_hash TEXT NOT NULL,
                    quote_text TEXT NOT NULL,
                    observed_at INTEGER NOT NULL,
                    PRIMARY KEY (member_scope, category, topic, quote_hash)
                )
                """
            )

    def observe(
        self,
        *,
        scope: str,
        role: str,
        mode: object,
        category: str,
        utterance: str,
        now: int | None = None,
    ) -> EvidenceVerdict:
        """Record a verbatim first-person observation and test whether promotion threshold is met."""
        if not is_valid_family_scope(scope):
            return EvidenceVerdict(False, False, 0, "", "invalid_family_scope")
        policy = memory_mode(mode, role)
        if policy == "history_only":
            return EvidenceVerdict(False, False, 0, "", "history_only_policy")
        if category not in {"interest", "learning"}:
            return EvidenceVerdict(False, False, 0, "", "unsupported_category")

        clean = (utterance or "").strip().rstrip("。！!")
        if not clean or len(clean) > 80:
            return EvidenceVerdict(False, False, 0, "", "invalid_length")
        body, explicit = _EXPLICIT_PREFIX.subn("", clean)
        if not body.startswith("我"):
            return EvidenceVerdict(False, False, 0, "", "not_first_person")
        if _DISALLOWED_EVIDENCE.search(body):
            return EvidenceVerdict(False, False, 0, "", "disallowed_cue")

        topics = RECALL_TOPIC.findall(body)
        if len(topics) != 1:
            return EvidenceVerdict(False, False, 0, "", "topic_not_unique_or_unknown")
        topic = topics[0]

        if policy == "explicit" and not explicit:
            return EvidenceVerdict(False, False, 0, "", "explicit_request_required")

        canonical = f"我喜欢{topic}" if category == "interest" else f"我在学习{topic}"
        quote_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        ts = int(time.time()) if now is None else int(now)

        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            db.execute(
                """
                INSERT INTO evidence_observations(
                    member_scope, category, topic, quote_hash, quote_text, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(member_scope, category, topic, quote_hash) DO NOTHING
                """,
                (scope, category, topic, quote_hash, body[:80], ts),
            )
            rows = db.execute(
                """
                SELECT quote_hash FROM evidence_observations
                WHERE member_scope = ? AND category = ? AND topic = ?
                ORDER BY observed_at ASC, quote_hash
                """,
                (scope, category, topic),
            ).fetchall()

        hashes = tuple(str(r[0]) for r in rows)
        distinct_count = len(hashes)
        required = 1 if (policy == "explicit" and explicit) else self.min_distinct_evidence
        ready = distinct_count >= required
        return EvidenceVerdict(
            accepted=True,
            ready_for_promotion=ready,
            distinct_count=distinct_count,
            canonical_fact=canonical,
            reason="ready" if ready else "awaiting_more_evidence",
            evidence_hashes=hashes,
        )
