"""D-Skill / SKILL-KD Offline Teacher-to-Student Skill Distillation Pipeline.

Pure, isolated module (Wave 3 #7, Module-First / Wire-Later).
Distills bounded, public teacher outputs into versioned, falsifiable local
`SkillContract` entries that execute locally in <1 ms with zero cloud calls.

Hard invariants (non-negotiable):
1. Privacy boundary: member transcripts, personal identifiers, and private
   scopes are rejected before any teacher invocation (`sanitize_public_spec`).
2. Intent != authorization: teacher output is an untrusted JSON data payload,
   never executable code (`eval`/`exec` are forbidden).
3. Contrastive + Non-Regression Gate: every candidate must pass AntiPattern
   veto, deterministic Rubric validation, ALL positive AND negative contrastive
   replay cases, and (when updating an existing skill) `revise_contract` with
   zero regressions and >=1 strictly repaired case.
4. Automatic failure learning: rejected candidates are hashed and recorded into
   `AntiPatternRegistry` so repeated teacher mistakes are vetoed immediately.
5. Honest telemetry: exposes raw numerator/denominator counters (never hidden
   or conflated with synthetic gains).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .skill_contracts import (
    DEFAULT_TTL_S,
    AntiPattern,
    AntiPatternRegistry,
    ApplicabilityRule,
    ReplayCase,
    RevisionVerdict,
    RubricRegistry,
    SkillContract,
    SkillContractStore,
    default_rubric_registry,
)

# Patterns that must NEVER cross into a public distillation prompt.
_PRIVATE_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("family_scope", re.compile(r"family:(?:member|parent):[A-Za-z0-9_:-]+")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("cn_phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("id_card", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("secret_token", re.compile(r"(?:sk-|xsc_|ghp_|AIza)[A-Za-z0-9_-]{8,}")),
    ("private_path", re.compile(r"/(?:home|Users)/[^\s/]+/[^\s]+")),
)

_MAX_PROMPT_CHARS = 800
_MAX_PAYLOAD_CHARS = 8192

TeacherCallable = Callable[[str, str], str]


class PrivacyBoundaryError(ValueError):
    """Raised when a distillation task spec appears to contain private data."""


def check_public_spec(text: str) -> tuple[bool, str]:
    """Verify a distillation prompt/spec is bounded and free of private PII/scopes."""
    clean = (text or "").strip()
    if not clean:
        return False, "empty_spec"
    if len(clean) > _MAX_PROMPT_CHARS:
        return False, "spec_too_long"
    for label, pattern in _PRIVATE_LEAK_PATTERNS:
        if pattern.search(clean):
            return False, f"private_leak:{label}"
    return True, "ok"


@dataclass(frozen=True)
class ContrastiveExample:
    """One contrastive replay case for D-Skill / SKILL-KD verification.

    `role` is either `"positive"` (in-scope, must match and produce expected
    output) or `"negative"` (out-of-scope or boundary trap, must NOT trigger
    a false positive).
    """

    case_id: str
    input_text: str
    expected_applicable: bool
    expected_output: str | None = None
    public: bool = True
    role: str = "positive"  # "positive" | "negative"

    def to_replay_case(self) -> ReplayCase:
        return ReplayCase(
            case_id=self.case_id,
            input_text=self.input_text,
            expected_applicable=self.expected_applicable,
            expected_output=self.expected_output,
            public=self.public,
        )


@dataclass(frozen=True)
class DistillationSpec:
    """Bounded, public specification for distilling one local deterministic skill."""

    skill_id: str
    kind: str  # "knowledge" | "experience" | "tool"
    description: str
    teacher_prompt: str
    applicability: ApplicabilityRule
    rubric_id: str
    contrastive_examples: tuple[ContrastiveExample, ...]
    protected_invariants: tuple[str, ...] = ()
    ttl_s: int = DEFAULT_TTL_S

    def validate_public(self) -> tuple[bool, str]:
        if not self.skill_id or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,63}", self.skill_id):
            return False, "invalid_skill_id"
        if self.kind not in {"knowledge", "experience", "tool"}:
            return False, "invalid_kind"
        for field_name, value in (
            ("description", self.description),
            ("teacher_prompt", self.teacher_prompt),
        ):
            ok, reason = check_public_spec(value)
            if not ok:
                return False, f"{field_name}:{reason}"
        if not self.contrastive_examples:
            return False, "contrastive_examples_required"
        pos = [e for e in self.contrastive_examples if e.role == "positive"]
        neg = [e for e in self.contrastive_examples if e.role == "negative"]
        if not pos or not neg:
            return False, "both_positive_and_negative_examples_required"
        for ex in self.contrastive_examples:
            ok, reason = check_public_spec(ex.input_text)
            if not ok:
                return False, f"example:{ex.case_id}:{reason}"
        return True, "ok"


@dataclass(frozen=True)
class DistillationOutcome:
    """Auditable outcome of a single offline distillation attempt."""

    accepted: bool
    action: str  # "published" | "revised" | "rejected"
    reason: str
    skill_id: str
    contract_key: str | None = None
    version: int | None = None
    positive_passed: int = 0
    positive_total: int = 0
    negative_passed: int = 0
    negative_total: int = 0
    failed_case_ids: tuple[str, ...] = ()
    vetoed_by: str | None = None
    recorded_anti_pattern_id: str | None = None
    repaired_cases: tuple[str, ...] = ()
    regressed_cases: tuple[str, ...] = ()
    teacher_elapsed_ms: float = 0.0
    verify_elapsed_ms: float = 0.0


@dataclass(frozen=True)
class StudentResult:
    """Result of executing a distilled local skill with zero cloud calls."""

    handled: bool
    skill_id: str | None
    contract_key: str | None
    output: str | None
    reason: str
    elapsed_ms: float


@dataclass
class DistillationStats:
    """Raw numerator/denominator counters (no synthetic extrapolations)."""

    distill_attempts: int = 0
    distill_published: int = 0
    distill_revised: int = 0
    distill_rejected: int = 0
    anti_patterns_recorded: int = 0
    student_queries: int = 0
    student_hits: int = 0
    student_misses: int = 0
    student_total_ms: float = 0.0

    def snapshot(self) -> dict[str, Any]:
        avg_ms = (
            round(self.student_total_ms / self.student_queries, 4)
            if self.student_queries > 0
            else 0.0
        )
        return {
            "distill_attempts": self.distill_attempts,
            "distill_published": self.distill_published,
            "distill_revised": self.distill_revised,
            "distill_rejected": self.distill_rejected,
            "anti_patterns_recorded": self.anti_patterns_recorded,
            "student_hits": self.student_hits,
            "student_queries": self.student_queries,
            "student_misses": self.student_misses,
            "student_avg_ms": avg_ms,
        }


# ---------------------------------------------------------------------------
# Built-in deterministic household rubrics (extending Skill-V default rubrics)
# ---------------------------------------------------------------------------

_AFFINE_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def _validate_affine_unit_payload(payload: str) -> bool:
    """Validate a canonical affine conversion payload: JSON object with
    source_unit, target_unit, a, b, c (exact integers, gcd=1, c>0, a>0) and >=2 anchors.
    """
    if not isinstance(payload, str) or len(payload) > 1024:
        return False
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, dict):
        return False
    src = data.get("source_unit")
    dst = data.get("target_unit")
    a, b, c = data.get("a"), data.get("b"), data.get("c")
    anchors = data.get("anchors")
    if not (isinstance(src, str) and src.strip() and isinstance(dst, str) and dst.strip()):
        return False
    if any(type(v) is not int or abs(v) > 100_000_000 for v in (a, b, c)):
        return False
    if a <= 0 or c <= 0 or math.gcd(a, b, c) != 1:
        return False
    if not isinstance(anchors, list) or len(anchors) < 2:
        return False
    seen_x: set[Fraction] = set()
    for pair in anchors:
        if not isinstance(pair, list) or len(pair) != 2:
            return False
        try:
            fx = Fraction(str(pair[0]))
            fy = Fraction(str(pair[1]))
        except (ValueError, ZeroDivisionError):
            return False
        seen_x.add(fx)
        if Fraction(a, c) * fx + Fraction(b, c) != fy:
            return False
    return len(seen_x) >= 2


def _format_fraction(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    as_float = float(val)
    rendered = f"{as_float:.4f}".rstrip("0").rstrip(".")
    return rendered


def _execute_affine_unit_payload(payload: str, text: str) -> str | None:
    if not _validate_affine_unit_payload(payload):
        return None
    data = json.loads(payload)
    src = data["source_unit"]
    dst = data["target_unit"]
    a, b, c = data["a"], data["b"], data["c"]
    m = _AFFINE_NUM_RE.search(text or "")
    if not m:
        return None
    try:
        x = Fraction(m.group(1))
    except ValueError:
        return None
    # Detect direction: if target_unit appears before source_unit or prompt asks reverse.
    pos_src = (text or "").find(src)
    pos_dst = (text or "").find(dst)
    if pos_dst != -1 and (pos_src == -1 or pos_dst < pos_src):
        # Inverse: x = (y * c - b) / a
        res = (x * c - b) / a
        return f"{m.group(1)}{dst} = {_format_fraction(res)}{src}"
    res = (a * x + b) / c
    return f"{m.group(1)}{src} = {_format_fraction(res)}{dst}"


def _validate_checklist_payload(payload: str) -> bool:
    """Validate a bounded ordered checklist JSON payload: {"title": str, "steps": [str, ...]}."""
    if not isinstance(payload, str) or len(payload) > 2048:
        return False
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, dict):
        return False
    title = data.get("title")
    steps = data.get("steps")
    if not isinstance(title, str) or not (1 <= len(title.strip()) <= 60):
        return False
    if not isinstance(steps, list) or not (2 <= len(steps) <= 8):
        return False
    seen: set[str] = set()
    for step in steps:
        if not isinstance(step, str):
            return False
        s = step.strip()
        if not (2 <= len(s) <= 80) or s in seen:
            return False
        seen.add(s)
    return True


def _execute_checklist_payload(payload: str, _text: str) -> str | None:
    if not _validate_checklist_payload(payload):
        return None
    data = json.loads(payload)
    steps = [s.strip() for s in data["steps"]]
    numbered = "；".join(f"{idx + 1}. {step}" for idx, step in enumerate(steps))
    return f"{data['title'].strip()}：{numbered}"


def build_distillation_rubrics() -> RubricRegistry:
    """Return a RubricRegistry pre-populated with Skill-V + D-Skill household rubrics."""
    from . import skill_catalog

    reg = default_rubric_registry()
    for skill_name in skill_catalog.SKILLS:
        def _exec_catalog(payload: str, text: str, name: str = skill_name) -> str | None:
            plan = skill_catalog.validated(name, payload)
            req = skill_catalog.identify_skill(text)
            if plan is None or req is None or req.skill != name:
                return None
            return skill_catalog.execute(req, plan)

        reg.register(
            f"catalog:{skill_name}",
            lambda raw, name=skill_name: skill_catalog.validated(name, raw) is not None,
            _exec_catalog,
        )
    reg.register("distill:affine_unit", _validate_affine_unit_payload, _execute_affine_unit_payload)
    reg.register("distill:checklist", _validate_checklist_payload, _execute_checklist_payload)
    return reg


# ---------------------------------------------------------------------------
# Offline D-Skill / SKILL-KD Distillation Engine & Local Student Runtime
# ---------------------------------------------------------------------------

def _normalize_teacher_payload(raw: str) -> str:
    """Strip optional markdown code fences around JSON without altering semantics."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    return text


def _evaluate_contrastive(
    contract: SkillContract,
    examples: Sequence[ContrastiveExample],
    rubrics: RubricRegistry,
) -> tuple[int, int, int, int, tuple[str, ...]]:
    """Evaluate contract across all positive & negative contrastive examples."""
    pos_pass = pos_total = neg_pass = neg_total = 0
    failed: list[str] = []
    for ex in examples:
        applicable, _ = contract.applicability.matches(ex.input_text, public=ex.public)
        ok = applicable == ex.expected_applicable
        if ok and applicable and ex.expected_output is not None:
            actual = rubrics.execute(contract.rubric_id, contract.payload, ex.input_text)
            ok = actual == ex.expected_output
        if ex.role == "negative":
            neg_total += 1
            if ok:
                neg_pass += 1
            else:
                failed.append(ex.case_id)
        else:
            pos_total += 1
            if ok:
                pos_pass += 1
            else:
                failed.append(ex.case_id)
    return pos_pass, pos_total, neg_pass, neg_total, tuple(failed)


class DSkillDistiller:
    """Offline teacher-to-student skill distiller with contrastive & non-regression gates."""

    def __init__(
        self,
        contract_store: SkillContractStore,
        anti_patterns: AntiPatternRegistry,
        rubrics: RubricRegistry | None = None,
    ) -> None:
        self.contracts = contract_store
        self.anti_patterns = anti_patterns
        self.rubrics = rubrics if rubrics is not None else build_distillation_rubrics()
        self.stats = DistillationStats()

    def _record_failure(
        self,
        skill_id: str,
        payload: str,
        signature: str,
        attribution: str,
        remedy: str,
        *,
        now: int | None = None,
    ) -> str:
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        pattern_id = f"ap:{skill_id}:{signature}:{digest[:12]}"
        inserted = self.anti_patterns.record(
            AntiPattern(
                pattern_id=pattern_id,
                skill_id=skill_id,
                failure_signature=signature,
                attribution=attribution,
                remedy=remedy,
                payload_sha256=digest,
                created_at=int(time.time()) if now is None else int(now),
            )
        )
        if inserted:
            self.stats.anti_patterns_recorded += 1
        return pattern_id

    def distill(
        self,
        spec: DistillationSpec,
        teacher: TeacherCallable,
        *,
        extra_replay_cases: Sequence[ReplayCase] = (),
        now: int | None = None,
    ) -> DistillationOutcome:
        """Run one offline distillation pass: privacy check -> teacher -> veto -> rubric -> contrastive -> publish/revise."""
        self.stats.distill_attempts += 1

        # 1. Privacy & boundedness gate BEFORE calling teacher.
        pub_ok, pub_reason = spec.validate_public()
        if not pub_ok:
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason=f"privacy_or_spec_rejected:{pub_reason}",
                skill_id=spec.skill_id,
            )

        # 2. Invoke teacher with ONLY the bounded public prompt (never user input).
        t0 = time.perf_counter()
        try:
            raw_output = teacher(spec.skill_id, spec.teacher_prompt)
        except Exception as exc:
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason=f"teacher_error:{type(exc).__name__}",
                skill_id=spec.skill_id,
                teacher_elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        teacher_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        v0 = time.perf_counter()
        payload = _normalize_teacher_payload(raw_output)
        if not payload or len(payload) > _MAX_PAYLOAD_CHARS:
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason="payload_empty_or_oversized",
                skill_id=spec.skill_id,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=round((time.perf_counter() - v0) * 1000.0, 3),
            )

        # 3. Anti-pattern veto check BEFORE rubric/replay execution.
        veto = self.anti_patterns.check_veto(
            spec.skill_id,
            payload,
            applicability_json=spec.applicability.to_json(),
        )
        if veto is not None:
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason="vetoed_by_anti_pattern",
                skill_id=spec.skill_id,
                vetoed_by=veto.pattern_id,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=round((time.perf_counter() - v0) * 1000.0, 3),
            )

        # 4. Deterministic rubric validation.
        if not self.rubrics.validate(spec.rubric_id, payload):
            ap_id = self._record_failure(
                spec.skill_id,
                payload,
                "rubric_validation_failed",
                f"teacher output failed rubric {spec.rubric_id}",
                "return canonical JSON matching rubric schema",
                now=now,
            )
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason="rubric_validation_failed",
                skill_id=spec.skill_id,
                recorded_anti_pattern_id=ap_id,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=round((time.perf_counter() - v0) * 1000.0, 3),
            )

        # 5. Build candidate contract & run contrastive evaluation.
        existing = self.contracts.get_active(spec.skill_id, now=now)
        next_version = (existing.version + 1) if existing is not None else 1
        candidate = SkillContract(
            skill_id=spec.skill_id,
            version=next_version,
            kind=spec.kind,
            description=spec.description,
            applicability=spec.applicability,
            rubric_id=spec.rubric_id,
            protected_invariants=spec.protected_invariants,
            payload=payload,
            supersedes=existing.key if existing is not None else None,
            ttl_s=spec.ttl_s,
        )

        pos_pass, pos_total, neg_pass, neg_total, failed_ids = _evaluate_contrastive(
            candidate, spec.contrastive_examples, self.rubrics
        )
        if failed_ids:
            ap_id = self._record_failure(
                spec.skill_id,
                payload,
                "contrastive_gate_failed",
                f"failed cases: {','.join(failed_ids)}",
                "satisfy all positive outputs and reject all negative traps",
                now=now,
            )
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason="contrastive_gate_failed",
                skill_id=spec.skill_id,
                positive_passed=pos_pass,
                positive_total=pos_total,
                negative_passed=neg_pass,
                negative_total=neg_total,
                failed_case_ids=failed_ids,
                recorded_anti_pattern_id=ap_id,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=round((time.perf_counter() - v0) * 1000.0, 3),
            )

        # 6. Publish initial v1 OR run strict non-regression revision for v(N+1).
        if existing is None:
            init_verdict: RevisionVerdict = self.contracts.publish_initial(
                candidate,
                self.rubrics,
                self.anti_patterns,
                now=now,
            )
            verify_ms = round((time.perf_counter() - v0) * 1000.0, 3)
            if not init_verdict.accepted:
                self.stats.distill_rejected += 1
                return DistillationOutcome(
                    accepted=False,
                    action="rejected",
                    reason=init_verdict.reason,
                    skill_id=spec.skill_id,
                    positive_passed=pos_pass,
                    positive_total=pos_total,
                    negative_passed=neg_pass,
                    negative_total=neg_total,
                    vetoed_by=init_verdict.vetoed_by,
                    teacher_elapsed_ms=teacher_ms,
                    verify_elapsed_ms=verify_ms,
                )
            self.stats.distill_published += 1
            return DistillationOutcome(
                accepted=True,
                action="published",
                reason="published",
                skill_id=spec.skill_id,
                contract_key=init_verdict.new_key or candidate.key,
                version=candidate.version,
                positive_passed=pos_pass,
                positive_total=pos_total,
                negative_passed=neg_pass,
                negative_total=neg_total,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=verify_ms,
            )

        replay_cases = tuple(ex.to_replay_case() for ex in spec.contrastive_examples) + tuple(
            extra_replay_cases
        )
        verdict: RevisionVerdict = self.contracts.revise_contract(
            existing.key,
            candidate,
            replay_cases,
            self.rubrics,
            self.anti_patterns,
            now=now,
        )
        verify_ms = round((time.perf_counter() - v0) * 1000.0, 3)
        if not verdict.accepted:
            ap_id = None
            if verdict.reason == "historical_regression_detected":
                ap_id = self._record_failure(
                    spec.skill_id,
                    payload,
                    "historical_regression_detected",
                    f"regressed: {','.join(verdict.regressed_cases)}",
                    "preserve all previously passing replay cases",
                    now=now,
                )
            self.stats.distill_rejected += 1
            return DistillationOutcome(
                accepted=False,
                action="rejected",
                reason=verdict.reason,
                skill_id=spec.skill_id,
                positive_passed=pos_pass,
                positive_total=pos_total,
                negative_passed=neg_pass,
                negative_total=neg_total,
                vetoed_by=verdict.vetoed_by,
                recorded_anti_pattern_id=ap_id,
                repaired_cases=verdict.repaired_cases,
                regressed_cases=verdict.regressed_cases,
                teacher_elapsed_ms=teacher_ms,
                verify_elapsed_ms=verify_ms,
            )

        self.stats.distill_revised += 1
        return DistillationOutcome(
            accepted=True,
            action="revised",
            reason="revised",
            skill_id=spec.skill_id,
            contract_key=verdict.new_key,
            version=candidate.version,
            positive_passed=pos_pass,
            positive_total=pos_total,
            negative_passed=neg_pass,
            negative_total=neg_total,
            repaired_cases=verdict.repaired_cases,
            teacher_elapsed_ms=teacher_ms,
            verify_elapsed_ms=verify_ms,
        )


class LocalSkillStudent:
    """Zero-cloud, millisecond local executor over distilled Skill-V contracts."""

    def __init__(
        self,
        contract_store: SkillContractStore,
        rubrics: RubricRegistry | None = None,
        stats: DistillationStats | None = None,
    ) -> None:
        self.contracts = contract_store
        self.rubrics = rubrics if rubrics is not None else build_distillation_rubrics()
        self.stats = stats if stats is not None else DistillationStats()

    def answer(
        self,
        text: str,
        skill_ids: Sequence[str],
        *,
        public: bool = False,
        now: int | None = None,
    ) -> StudentResult:
        """Attempt to resolve `text` locally using active distilled skills."""
        t0 = time.perf_counter()
        self.stats.student_queries += 1
        for sid in skill_ids:
            contract, reason = self.contracts.filter_applicable(
                sid, text, public=public, now=now
            )
            if contract is None:
                continue
            out = self.rubrics.execute(contract.rubric_id, contract.payload, text)
            if out is not None:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                self.stats.student_hits += 1
                self.stats.student_total_ms += elapsed_ms
                return StudentResult(
                    handled=True,
                    skill_id=contract.skill_id,
                    contract_key=contract.key,
                    output=out,
                    reason=reason,
                    elapsed_ms=elapsed_ms,
                )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        self.stats.student_misses += 1
        self.stats.student_total_ms += elapsed_ms
        return StudentResult(
            handled=False,
            skill_id=None,
            contract_key=None,
            output=None,
            reason="no_applicable_distilled_skill",
            elapsed_ms=elapsed_ms,
        )


__all__ = [
    "ContrastiveExample",
    "DSkillDistiller",
    "DistillationOutcome",
    "DistillationSpec",
    "DistillationStats",
    "LocalSkillStudent",
    "PrivacyBoundaryError",
    "StudentResult",
    "build_distillation_rubrics",
    "check_public_spec",
]
