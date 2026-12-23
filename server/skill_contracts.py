"""Skill-V falsifiable skill contracts, non-regression revision, and SkillSmith anti-pattern veto.

Pure, isolated module (Wave 1 W3). Does not touch live AB databases or main routing.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import skill_catalog

DEFAULT_TTL_S = 30 * 86400


@dataclass(frozen=True)
class ApplicabilityRule:
    """Deterministic applicability filter to avoid mis-invoking stored skills."""

    include_patterns: tuple[str, ...]
    exclude_patterns: tuple[str, ...] = ()
    max_chars: int = 120
    allow_public: bool = True

    def matches(self, text: str, *, public: bool = False) -> tuple[bool, str]:
        clean = (text or "").strip()
        if not clean:
            return False, "empty_input"
        if public and not self.allow_public:
            return False, "public_disallowed"
        if len(clean) > self.max_chars:
            return False, "input_too_long"
        for pattern in self.exclude_patterns:
            if re.search(pattern, clean):
                return False, "excluded_by_rule"
        for pattern in self.include_patterns:
            if re.search(pattern, clean):
                return True, "matched"
        return False, "no_include_match"

    def to_json(self) -> str:
        return json.dumps(
            {
                "include_patterns": list(self.include_patterns),
                "exclude_patterns": list(self.exclude_patterns),
                "max_chars": self.max_chars,
                "allow_public": self.allow_public,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> ApplicabilityRule:
        data = json.loads(raw)
        return cls(
            include_patterns=tuple(str(p) for p in data.get("include_patterns", ())),
            exclude_patterns=tuple(str(p) for p in data.get("exclude_patterns", ())),
            max_chars=int(data.get("max_chars", 120)),
            allow_public=bool(data.get("allow_public", True)),
        )


@dataclass(frozen=True)
class SkillContract:
    """Versioned, falsifiable skill contract linking intent to executable rubrics."""

    skill_id: str
    version: int
    kind: str  # "knowledge" | "experience" | "tool"
    description: str
    applicability: ApplicabilityRule
    rubric_id: str
    protected_invariants: tuple[str, ...]
    payload: str
    supersedes: str | None = None
    ttl_s: int = DEFAULT_TTL_S

    @property
    def key(self) -> str:
        return f"xs_contract_v{self.version}_{self.skill_id}"

    def payload_sha256(self) -> str:
        return hashlib.sha256(self.payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReplayCase:
    """Historical replay evidence used to enforce non-regression on boundary revisions."""

    case_id: str
    input_text: str
    expected_applicable: bool
    expected_output: str | None = None
    public: bool = False
    source_trace_id: str = ""


@dataclass(frozen=True)
class AntiPattern:
    """SkillSmith-style failure signature recorded to veto repeated mistakes."""

    pattern_id: str
    skill_id: str
    failure_signature: str
    attribution: str
    remedy: str
    payload_sha256: str = ""
    forbidden_substring: str = ""
    created_at: int = 0


@dataclass(frozen=True)
class RevisionVerdict:
    accepted: bool
    reason: str
    new_key: str = ""
    repaired_cases: tuple[str, ...] = field(default_factory=tuple)
    regressed_cases: tuple[str, ...] = field(default_factory=tuple)
    vetoed_by: str = ""


class RubricRegistry:
    """Deterministic validator and optional executor registry for skill contracts."""

    def __init__(self) -> None:
        self._validators: dict[str, Callable[[str], bool]] = {}
        self._executors: dict[str, Callable[[str, str], str]] = {}

    def register(
        self,
        rubric_id: str,
        validator: Callable[[str], bool],
        executor: Callable[[str, str], str] | None = None,
    ) -> None:
        self._validators[rubric_id] = validator
        if executor is not None:
            self._executors[rubric_id] = executor

    def validate(self, rubric_id: str, payload: str) -> bool:
        fn = self._validators.get(rubric_id)
        if fn is None:
            return False
        try:
            return bool(fn(payload))
        except Exception:
            return False

    def execute(self, rubric_id: str, payload: str, text: str) -> str | None:
        fn = self._executors.get(rubric_id)
        if fn is None:
            return None
        return fn(payload, text)


def default_rubric_registry() -> RubricRegistry:
    """Pre-register deterministic rubrics wrapping existing skill_catalog validators."""
    reg = RubricRegistry()
    for skill_name in skill_catalog.SKILLS:
        reg.register(
            f"catalog:{skill_name}",
            lambda raw, name=skill_name: skill_catalog.validated(name, raw) is not None,
        )
    return reg


class AntiPatternRegistry:
    """SQLite-backed anti-pattern store that vetoes proposals repeating known failures."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_anti_patterns (
                    pattern_id TEXT PRIMARY KEY,
                    skill_id TEXT NOT NULL,
                    failure_signature TEXT NOT NULL,
                    attribution TEXT NOT NULL,
                    remedy TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL DEFAULT '',
                    forbidden_substring TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_anti_patterns_skill ON skill_anti_patterns(skill_id)"
            )

    def record(self, pattern: AntiPattern) -> bool:
        now = pattern.created_at or int(time.time())
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            cur = db.execute(
                """
                INSERT INTO skill_anti_patterns(
                    pattern_id, skill_id, failure_signature, attribution,
                    remedy, payload_sha256, forbidden_substring, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_id) DO NOTHING
                """,
                (
                    pattern.pattern_id,
                    pattern.skill_id,
                    pattern.failure_signature,
                    pattern.attribution,
                    pattern.remedy,
                    pattern.payload_sha256,
                    pattern.forbidden_substring,
                    now,
                ),
            )
            return cur.rowcount == 1

    def check_veto(
        self,
        skill_id: str,
        payload: str,
        *,
        applicability_json: str = "",
    ) -> AntiPattern | None:
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        haystack = payload + "\n" + applicability_json
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            rows = db.execute(
                """
                SELECT pattern_id, skill_id, failure_signature, attribution,
                       remedy, payload_sha256, forbidden_substring, created_at
                FROM skill_anti_patterns
                WHERE skill_id = ? OR skill_id = '*'
                ORDER BY created_at DESC, pattern_id
                """,
                (skill_id,),
            ).fetchall()
        for row in rows:
            ap = AntiPattern(*row)
            if ap.payload_sha256 and ap.payload_sha256 == digest:
                return ap
            if ap.forbidden_substring and ap.forbidden_substring in haystack:
                return ap
        return None


class SkillContractStore:
    """Isolated SQLite store for versioned Skill-V contracts with atomic non-regression revision."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_contracts (
                    key TEXT PRIMARY KEY,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    description TEXT NOT NULL,
                    applicability_json TEXT NOT NULL,
                    rubric_id TEXT NOT NULL,
                    protected_invariants_json TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    supersedes TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    ttl_s INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    revoke_reason TEXT NOT NULL DEFAULT ''
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_contracts_skill_status ON skill_contracts(skill_id, status)"
            )

    @staticmethod
    def _row_to_contract(row: tuple) -> tuple[SkillContract, str, int]:
        (
            _key,
            skill_id,
            version,
            kind,
            description,
            app_json,
            rubric_id,
            inv_json,
            payload,
            supersedes,
            status,
            ttl_s,
            updated_at,
        ) = row
        contract = SkillContract(
            skill_id=skill_id,
            version=int(version),
            kind=kind,
            description=description,
            applicability=ApplicabilityRule.from_json(app_json),
            rubric_id=rubric_id,
            protected_invariants=tuple(json.loads(inv_json)),
            payload=payload,
            supersedes=supersedes,
            ttl_s=int(ttl_s),
        )
        return contract, str(status), int(updated_at)

    def get(self, key: str) -> tuple[SkillContract, str, int] | None:
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            row = db.execute(
                """
                SELECT key, skill_id, version, kind, description, applicability_json,
                       rubric_id, protected_invariants_json, payload, supersedes,
                       status, ttl_s, updated_at
                FROM skill_contracts WHERE key = ?
                """,
                (key,),
            ).fetchone()
        return self._row_to_contract(row) if row else None

    def get_active(self, skill_id: str, *, now: int | None = None) -> SkillContract | None:
        ts = int(time.time()) if now is None else int(now)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db:
            row = db.execute(
                """
                SELECT key, skill_id, version, kind, description, applicability_json,
                       rubric_id, protected_invariants_json, payload, supersedes,
                       status, ttl_s, updated_at
                FROM skill_contracts
                WHERE skill_id = ? AND status = 'active'
                ORDER BY version DESC LIMIT 1
                """,
                (skill_id,),
            ).fetchone()
        if not row:
            return None
        contract, _status, updated_at = self._row_to_contract(row)
        if not (ts - contract.ttl_s <= updated_at <= ts + 5):
            return None
        return contract

    def publish_initial(
        self,
        contract: SkillContract,
        rubrics: RubricRegistry,
        anti_patterns: AntiPatternRegistry | None = None,
        *,
        now: int | None = None,
    ) -> RevisionVerdict:
        if contract.version < 1 or contract.supersedes is not None:
            return RevisionVerdict(False, "invalid_initial_version")
        if anti_patterns is not None:
            veto = anti_patterns.check_veto(
                contract.skill_id,
                contract.payload,
                applicability_json=contract.applicability.to_json(),
            )
            if veto is not None:
                return RevisionVerdict(False, "vetoed_by_anti_pattern", vetoed_by=veto.pattern_id)
        if not rubrics.validate(contract.rubric_id, contract.payload):
            return RevisionVerdict(False, "rubric_validation_failed")
        ts = int(time.time()) if now is None else int(now)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            # Atomic insert only: existing active, superseded, or revoked key is never overwritten.
            cur = db.execute(
                """
                INSERT INTO skill_contracts(
                    key, skill_id, version, kind, description, applicability_json,
                    rubric_id, protected_invariants_json, payload, payload_sha256,
                    supersedes, status, ttl_s, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'active', ?, ?, ?)
                ON CONFLICT(key) DO NOTHING
                """,
                (
                    contract.key,
                    contract.skill_id,
                    contract.version,
                    contract.kind,
                    contract.description,
                    contract.applicability.to_json(),
                    contract.rubric_id,
                    json.dumps(list(contract.protected_invariants), ensure_ascii=False),
                    contract.payload,
                    contract.payload_sha256(),
                    contract.ttl_s,
                    ts,
                    ts,
                ),
            )
            if cur.rowcount != 1:
                return RevisionVerdict(False, "key_already_exists_or_revoked")
        return RevisionVerdict(True, "published", new_key=contract.key)

    def revoke(self, key: str, reason: str, *, now: int | None = None) -> bool:
        ts = int(time.time()) if now is None else int(now)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            cur = db.execute(
                """
                UPDATE skill_contracts
                SET status = 'revoked', revoke_reason = ?, updated_at = ?
                WHERE key = ? AND status = 'active'
                """,
                (reason.strip()[:200], ts, key),
            )
            return cur.rowcount == 1

    @staticmethod
    def _evaluate_case(
        contract: SkillContract,
        case: ReplayCase,
        rubrics: RubricRegistry,
    ) -> bool:
        applicable, _ = contract.applicability.matches(case.input_text, public=case.public)
        if applicable != case.expected_applicable:
            return False
        if applicable and case.expected_output is not None:
            actual = rubrics.execute(contract.rubric_id, contract.payload, case.input_text)
            if actual != case.expected_output:
                return False
        return True

    def revise_contract(
        self,
        current_key: str,
        candidate: SkillContract,
        replay_cases: list[ReplayCase] | tuple[ReplayCase, ...],
        rubrics: RubricRegistry,
        anti_patterns: AntiPatternRegistry | None = None,
        *,
        now: int | None = None,
    ) -> RevisionVerdict:
        """Outcome-grounded revision: preserve invariants, zero regressions, strict repair."""
        found = self.get(current_key)
        if not found:
            return RevisionVerdict(False, "current_contract_missing")
        current, status, _updated = found
        if status != "active":
            return RevisionVerdict(False, f"current_contract_{status}")
        if candidate.skill_id != current.skill_id:
            return RevisionVerdict(False, "skill_id_mismatch")
        if candidate.version != current.version + 1 or candidate.supersedes != current.key:
            return RevisionVerdict(False, "invalid_version_lineage")
        if not set(current.protected_invariants).issubset(set(candidate.protected_invariants)):
            return RevisionVerdict(False, "protected_invariant_dropped")
        if anti_patterns is not None:
            veto = anti_patterns.check_veto(
                candidate.skill_id,
                candidate.payload,
                applicability_json=candidate.applicability.to_json(),
            )
            if veto is not None:
                return RevisionVerdict(False, "vetoed_by_anti_pattern", vetoed_by=veto.pattern_id)
        if not rubrics.validate(candidate.rubric_id, candidate.payload):
            return RevisionVerdict(False, "rubric_validation_failed")
        if not replay_cases:
            return RevisionVerdict(False, "replay_evidence_required")

        repaired: list[str] = []
        regressed: list[str] = []
        for case in replay_cases:
            before_ok = self._evaluate_case(current, case, rubrics)
            after_ok = self._evaluate_case(candidate, case, rubrics)
            if before_ok and not after_ok:
                regressed.append(case.case_id)
            elif not before_ok and after_ok:
                repaired.append(case.case_id)

        if regressed:
            return RevisionVerdict(
                False,
                "historical_regression_detected",
                repaired_cases=tuple(repaired),
                regressed_cases=tuple(regressed),
            )
        if not repaired:
            return RevisionVerdict(False, "no_strict_improvement")

        ts = int(time.time()) if now is None else int(now)
        with closing(sqlite3.connect(self.db_path, timeout=1.0)) as db, db:
            # Re-verify current row is still active inside transaction to prevent race with revoke.
            still_active = db.execute(
                "SELECT 1 FROM skill_contracts WHERE key = ? AND status = 'active'",
                (current.key,),
            ).fetchone()
            if not still_active:
                return RevisionVerdict(False, "current_contract_changed_concurrently")
            cur = db.execute(
                """
                INSERT INTO skill_contracts(
                    key, skill_id, version, kind, description, applicability_json,
                    rubric_id, protected_invariants_json, payload, payload_sha256,
                    supersedes, status, ttl_s, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                ON CONFLICT(key) DO NOTHING
                """,
                (
                    candidate.key,
                    candidate.skill_id,
                    candidate.version,
                    candidate.kind,
                    candidate.description,
                    candidate.applicability.to_json(),
                    candidate.rubric_id,
                    json.dumps(list(candidate.protected_invariants), ensure_ascii=False),
                    candidate.payload,
                    candidate.payload_sha256(),
                    candidate.supersedes,
                    candidate.ttl_s,
                    ts,
                    ts,
                ),
            )
            if cur.rowcount != 1:
                return RevisionVerdict(False, "candidate_key_conflict")
            db.execute(
                "UPDATE skill_contracts SET status = 'superseded', updated_at = ? WHERE key = ?",
                (ts, current.key),
            )
        return RevisionVerdict(
            True,
            "revised",
            new_key=candidate.key,
            repaired_cases=tuple(repaired),
        )

    def filter_applicable(
        self,
        skill_id: str,
        text: str,
        *,
        public: bool = False,
        now: int | None = None,
    ) -> tuple[SkillContract | None, str]:
        """Applicability-aware filter: exclude candidates confidently inapplicable to the turn."""
        contract = self.get_active(skill_id, now=now)
        if contract is None:
            return None, "no_active_contract"
        ok, reason = contract.applicability.matches(text, public=public)
        return (contract, reason) if ok else (None, reason)
