"""Wave 4B: Nightly Local-Qwen4-Only Family Memory Consolidation Proposal Engine.

Hard security & governance invariants (fail-closed):
1. Local loopback Qwen4 ONLY: `validate_local_qwen4_url` permits ONLY loopback
   (`127.0.0.1` / `localhost` / `[::1]`) endpoints (default `http://127.0.0.1:18082/v1`),
   disables proxy env vars (`trust_env=False`), disables HTTP redirects
   (`follow_redirects=False`), and NEVER sends any cloud API key.
2. Strict `family:*` isolation: reads ONLY valid `family:*` scopes from the
   local household SQLite DB (`bitemporal_facts` and `evidence_observations`).
   Never reads or writes development store `project:*` or core AB `state.db`.
3. Proposals only — ZERO automatic memory writes or overwrites:
   - Never mutates `bitemporal_facts` or `family:member:*` directly.
   - Emits structured `NightlyProposalDraft` items requiring explicit parent
     approval (`requires_parent_approval=True`).
   - Deterministic anti-hallucination & privacy filter rejects any LLM draft
     that invents unknown `fact_key`s, targets non-`family:*` scopes, contains
     sensitive PII/secret cues, or tries to auto-promote child memory without
     parent confirmation.
4. Graceful offline degradation: when local Qwen4 is offline, timed out, or
   returns malformed JSON, deterministic rule-based proposals still complete
   cleanly with `qwen4_degraded=True`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .ab_bridge import is_valid_family_scope
from .bitemporal_memory import BitemporalFact, BitemporalFamilyMemory

DEFAULT_LOCAL_QWEN4_URL = "http://127.0.0.1:18082/v1"
DEFAULT_LOCAL_QWEN4_MODEL = "qwen4"
VALID_PROPOSAL_KINDS: frozenset[str] = frozenset(
    {
        "promote_verified_evidence",
        "flag_stale_fact",
        "flag_growth_transition",
        "consolidate_summary",
    }
)
_SENSITIVE_CUE_RE = re.compile(
    r"(?:密码|口令|token|api[_-]?key|身份证|手机号|家庭住址|银行卡|cvv|secret)",
    re.IGNORECASE,
)


def validate_local_qwen4_url(url: str) -> tuple[bool, str]:
    """Strict loopback-only validator matching `check_ab_governance.py` `local_only`."""
    raw = (url or "").strip()
    if not raw:
        return False, "empty_url"
    parsed = urlparse(raw)
    if parsed.scheme != "http":
        return False, f"disallowed_scheme:{parsed.scheme or 'missing'}"
    if parsed.username or parsed.password:
        return False, "embedded_credentials_disallowed"
    host = (parsed.hostname or "").strip().lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return False, f"non_loopback_host_rejected:{host or 'missing'}"
    if parsed.port is None or not (1 <= parsed.port <= 65535):
        return False, "explicit_loopback_port_required"
    return True, "ok"


@dataclass(frozen=True)
class NightlyProposalDraft:
    """One parent-reviewable proposal produced by nightly consolidation. Never auto-applied."""

    proposal_key: str
    member_scope: str
    kind: str  # promote_verified_evidence | flag_stale_fact | flag_growth_transition | consolidate_summary
    category: str
    topic: str
    title: str
    summary: str
    source: str  # "deterministic" | "local_qwen4"
    cited_fact_keys: tuple[str, ...]
    evidence_hashes: tuple[str, ...]
    requires_parent_approval: bool = True
    auto_applied: bool = False

    def __post_init__(self) -> None:
        if not self.requires_parent_approval or self.auto_applied:
            raise ValueError("Nightly consolidation drafts MUST require parent approval and never auto-apply")
        if not is_valid_family_scope(self.member_scope):
            raise ValueError(f"invalid family scope: {self.member_scope!r}")
        if self.kind not in VALID_PROPOSAL_KINDS:
            raise ValueError(f"unsupported proposal kind: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_key": self.proposal_key,
            "member_scope": self.member_scope,
            "kind": self.kind,
            "category": self.category,
            "topic": self.topic,
            "title": self.title,
            "summary": self.summary,
            "source": self.source,
            "cited_fact_keys": list(self.cited_fact_keys),
            "evidence_hashes": list(self.evidence_hashes),
            "requires_parent_approval": True,
            "auto_applied": False,
        }


@dataclass(frozen=True)
class NightlyConsolidationReport:
    """Read-only consolidation output for parent review."""

    ok: bool
    ran_at: int
    scopes_scanned: tuple[str, ...]
    facts_scanned: int
    evidence_groups_scanned: int
    proposals: tuple[NightlyProposalDraft, ...]
    rejected_llm_drafts: int
    qwen4_used: bool
    qwen4_degraded: bool
    qwen4_reason: str
    auto_writes_performed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ran_at": self.ran_at,
            "scopes_scanned": list(self.scopes_scanned),
            "facts_scanned": self.facts_scanned,
            "evidence_groups_scanned": self.evidence_groups_scanned,
            "proposals_count": len(self.proposals),
            "proposals": [p.to_dict() for p in self.proposals],
            "rejected_llm_drafts": self.rejected_llm_drafts,
            "qwen4_used": self.qwen4_used,
            "qwen4_degraded": self.qwen4_degraded,
            "qwen4_reason": self.qwen4_reason,
            "governance": {
                "local_loopback_only": True,
                "family_scope_only": True,
                "auto_writes_performed": self.auto_writes_performed,
                "requires_parent_approval": True,
            },
        }


def _proposal_key(scope: str, kind: str, category: str, topic: str, salt: str = "") -> str:
    raw = f"{scope}|{kind}|{category}|{topic}|{salt}".encode("utf-8")
    return "nightly_" + hashlib.sha256(raw).hexdigest()[:14]


def _read_family_scopes_and_facts(db_path: Path) -> tuple[list[str], list[BitemporalFact]]:
    """Read-only scan of valid `family:*` rows in `bitemporal_facts`."""
    if not db_path.is_file():
        return [], []
    bt = BitemporalFamilyMemory(db_path)
    scopes: list[str] = []
    with closing(sqlite3.connect(db_path, timeout=1.0)) as db:
        rows = db.execute("SELECT DISTINCT member_scope FROM bitemporal_facts ORDER BY member_scope").fetchall()
        for (scope,) in rows:
            s = str(scope or "")
            if is_valid_family_scope(s):
                scopes.append(s)
    facts: list[BitemporalFact] = []
    for scope in scopes:
        facts.extend(bt.growth_timeline(scope, limit=200))
    return scopes, facts


def _read_ready_evidence_groups(
    db_path: Path, *, min_distinct_evidence: int = 2
) -> list[dict[str, Any]]:
    """Read-only scan of `evidence_observations` groups reaching the proof floor."""
    if not db_path.is_file():
        return []
    with closing(sqlite3.connect(db_path, timeout=1.0)) as db:
        has_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='evidence_observations'"
        ).fetchone()
        if not has_table:
            return []
        rows = db.execute(
            """
            SELECT member_scope, category, topic, quote_hash, quote_text, observed_at
            FROM evidence_observations
            ORDER BY member_scope, category, topic, observed_at ASC
            """
        ).fetchall()

    grouped: dict[tuple[str, str, str], list[tuple[str, str, int]]] = {}
    for scope, cat, topic, qhash, qtext, obs_at in rows:
        s = str(scope or "")
        if not is_valid_family_scope(s):
            continue
        grouped.setdefault((s, str(cat), str(topic)), []).append((str(qhash), str(qtext), int(obs_at)))

    ready: list[dict[str, Any]] = []
    for (scope, cat, topic), items in grouped.items():
        if len(items) >= min_distinct_evidence:
            ready.append(
                {
                    "member_scope": scope,
                    "category": cat,
                    "topic": topic,
                    "distinct_count": len(items),
                    "evidence_hashes": tuple(h for h, _, _ in items),
                    "latest_quote": items[-1][1],
                }
            )
    return ready


def _extract_json_array(text: str) -> list[dict[str, Any]] | None:
    clean = (text or "").strip()
    if not clean:
        return None
    if clean.startswith("```"):
        lines = [ln for ln in clean.splitlines() if not ln.strip().startswith("```")]
        clean = "\n".join(lines).strip()
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("[")
        end = clean.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(clean[start : end + 1])
        except json.JSONDecodeError:
            return None
    if isinstance(parsed, dict) and isinstance(parsed.get("proposals"), list):
        parsed = parsed["proposals"]
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


class NightlyFamilyMemoryConsolidator:
    """Generates parent-reviewable nightly consolidation proposals using local Qwen4 only."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        local_qwen4_url: str | None = None,
        model_name: str = DEFAULT_LOCAL_QWEN4_MODEL,
        stale_days: int = 45,
        min_distinct_evidence: int = 2,
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.local_qwen4_url = (
            os.environ.get("XIAOSHU_LOCAL_QWEN4_URL", DEFAULT_LOCAL_QWEN4_URL)
            if local_qwen4_url is None
            else local_qwen4_url
        ).strip().rstrip("/")
        self.model_name = (model_name or DEFAULT_LOCAL_QWEN4_MODEL).strip()
        self.stale_days = max(7, int(stale_days))
        self.min_distinct_evidence = max(2, int(min_distinct_evidence))
        self.timeout_s = max(1.0, float(timeout_s))
        self._transport = transport
        self._clock = clock or time.time
        self._last_report: NightlyConsolidationReport | None = None

    def status(self) -> dict[str, Any]:
        url_ok, url_reason = validate_local_qwen4_url(self.local_qwen4_url)
        return {
            "enabled": True,
            "local_loopback_only": True,
            "local_url_valid": url_ok,
            "local_url_reason": url_reason,
            "model": self.model_name,
            "stale_days": self.stale_days,
            "requires_parent_approval": True,
            "auto_writes_allowed": False,
            "has_last_report": self._last_report is not None,
            "last_proposals_count": len(self._last_report.proposals) if self._last_report else 0,
        }

    def _deterministic_proposals(
        self,
        *,
        facts: list[BitemporalFact],
        evidence_groups: list[dict[str, Any]],
        now_ts: int,
    ) -> list[NightlyProposalDraft]:
        drafts: list[NightlyProposalDraft] = []
        active_keys_by_topic: dict[tuple[str, str, str], BitemporalFact] = {}
        lineage_by_topic: dict[tuple[str, str, str], list[BitemporalFact]] = {}

        for fact in facts:
            key = (fact.member_scope, fact.category, fact.topic)
            lineage_by_topic.setdefault(key, []).append(fact)
            if fact.status == "active":
                active_keys_by_topic[key] = fact

        # 1. Verified multi-observation evidence ready for parent review
        for grp in evidence_groups:
            tkey = (grp["member_scope"], grp["category"], grp["topic"])
            if tkey in active_keys_by_topic:
                continue
            quote = str(grp["latest_quote"]).strip()
            if _SENSITIVE_CUE_RE.search(quote):
                continue
            drafts.append(
                NightlyProposalDraft(
                    proposal_key=_proposal_key(
                        grp["member_scope"], "promote_verified_evidence", grp["category"], grp["topic"]
                    ),
                    member_scope=grp["member_scope"],
                    kind="promote_verified_evidence",
                    category=grp["category"],
                    topic=grp["topic"],
                    title=f"整理提案：确认关于「{grp['topic']}」的长期记录",
                    summary=(
                        f"近期累计 {grp['distinct_count']} 条独立一致表达（例如：{quote[:48]}），"
                        "建议由家长确认后记入双时效家庭记忆。"
                    ),
                    source="deterministic",
                    cited_fact_keys=(),
                    evidence_hashes=tuple(grp["evidence_hashes"]),
                )
            )

        # 2. Stale active facts older than `stale_days`
        stale_cutoff = now_ts - self.stale_days * 86400
        for fact in facts:
            if fact.status != "active":
                continue
            if fact.t_valid_from <= stale_cutoff:
                age_days = max(1, int((now_ts - fact.t_valid_from) // 86400))
                drafts.append(
                    NightlyProposalDraft(
                        proposal_key=_proposal_key(
                            fact.member_scope, "flag_stale_fact", fact.category, fact.topic, fact.fact_key
                        ),
                        member_scope=fact.member_scope,
                        kind="flag_stale_fact",
                        category=fact.category,
                        topic=fact.topic,
                        title=f"过期复核：「{fact.topic}」已 {age_days} 天未更新",
                        summary=f"当前有效记录「{fact.content[:48]}」已持续 {age_days} 天，请家长确认是否仍适用或标记失效。",
                        source="deterministic",
                        cited_fact_keys=(fact.fact_key,),
                        evidence_hashes=fact.evidence_hashes,
                    )
                )

        # 3. Growth transitions (topic has superseded history edges)
        for (scope, cat, topic), items in lineage_by_topic.items():
            invalidated = [f for f in items if f.status == "invalidated"]
            active = [f for f in items if f.status == "active"]
            if invalidated and active:
                latest = active[-1]
                drafts.append(
                    NightlyProposalDraft(
                        proposal_key=_proposal_key(
                            scope, "flag_growth_transition", cat, topic, latest.fact_key
                        ),
                        member_scope=scope,
                        kind="flag_growth_transition",
                        category=cat,
                        topic=topic,
                        title=f"成长脉络变化：「{topic}」已迭代 {len(items)} 个阶段",
                        summary=(
                            f"从早期记录演进至当前「{latest.content[:48]}」，"
                            "建议家长审阅是否保留为成长里程碑摘要。"
                        ),
                        source="deterministic",
                        cited_fact_keys=tuple(f.fact_key for f in items[-3:]),
                        evidence_hashes=latest.evidence_hashes,
                    )
                )

        return drafts

    async def _call_local_qwen4(
        self, facts: list[BitemporalFact]
    ) -> tuple[bool, list[dict[str, Any]], str]:
        """Call loopback-only local Qwen4 `/chat/completions` with strict safety fences."""
        url_ok, url_reason = validate_local_qwen4_url(self.local_qwen4_url)
        if not url_ok:
            return False, [], f"local_url_rejected:{url_reason}"
        if not facts:
            return True, [], "no_facts_for_llm"

        compact_facts = [
            {
                "fact_key": f.fact_key,
                "member_scope": f.member_scope,
                "category": f.category,
                "topic": f.topic,
                "content": f.content[:80],
                "status": f.status,
                "evidence_count": f.evidence_count,
            }
            for f in facts[:40]
        ]
        prompt = (
            "你是家庭记忆的夜间只读整理助手。请仅基于下面提供的结构化家庭事实，"
            "输出 JSON 数组（最多 3 条），每条包含字段："
            '{"member_scope":"family:...","category":"interest|learning|speech|format",'
            '"topic":"...","title":"...","summary":"...","cited_fact_keys":["..."]}。'
            "严禁编造 fact_key，严禁包含任何密码/电话/住址等隐私，严禁自动修改记忆。\n"
            + json.dumps(compact_facts, ensure_ascii=False)
        )
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": "仅输出合法 JSON 数组，不要输出多余说明。"},
                {"role": "user", "content": prompt},
            ],
        }
        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout_s,
            "trust_env": False,
            "follow_redirects": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    f"{self.local_qwen4_url}/chat/completions",
                    headers={"Content-Type": "application/json"},
                    json=payload,
                )
        except httpx.TimeoutException:
            return False, [], "qwen4_timeout"
        except httpx.RequestError as exc:
            return False, [], f"qwen4_unreachable:{type(exc).__name__}"
        except Exception as exc:
            return False, [], f"qwen4_error:{type(exc).__name__}"

        if 300 <= resp.status_code < 400:
            return False, [], "redirect_blocked"
        if resp.status_code != 200:
            return False, [], f"http_status:{resp.status_code}"

        try:
            body = resp.json()
            text = str(body["choices"][0]["message"]["content"])
        except Exception:
            return False, [], "malformed_chat_response"

        parsed = _extract_json_array(text)
        if parsed is None:
            return False, [], "malformed_json_proposals"
        return True, parsed, "ok"

    def _validate_llm_drafts(
        self,
        raw_items: list[dict[str, Any]],
        *,
        valid_facts_by_key: dict[str, BitemporalFact],
    ) -> tuple[list[NightlyProposalDraft], int]:
        """Anti-hallucination & privacy gate for local Qwen4 candidate proposals."""
        accepted: list[NightlyProposalDraft] = []
        rejected = 0

        for item in raw_items[:6]:
            scope = str(item.get("member_scope") or "").strip()
            category = str(item.get("category") or "").strip()
            topic = str(item.get("topic") or "").strip()[:32]
            title = str(item.get("title") or "").strip()[:80]
            summary = str(item.get("summary") or "").strip()[:200]
            cited_raw = item.get("cited_fact_keys")

            if not is_valid_family_scope(scope):
                rejected += 1
                continue
            if category not in {"interest", "learning", "speech", "format"}:
                rejected += 1
                continue
            if not topic or not title or not summary:
                rejected += 1
                continue
            if _SENSITIVE_CUE_RE.search(title) or _SENSITIVE_CUE_RE.search(summary):
                rejected += 1
                continue
            if not isinstance(cited_raw, list) or not cited_raw:
                rejected += 1
                continue

            cited_keys = tuple(str(k).strip() for k in cited_raw if str(k).strip())
            if not cited_keys:
                rejected += 1
                continue
            # Every cited fact_key MUST exist and belong to the exact same family scope.
            if any(
                k not in valid_facts_by_key or valid_facts_by_key[k].member_scope != scope
                for k in cited_keys
            ):
                rejected += 1
                continue

            ev_hashes: list[str] = []
            for k in cited_keys:
                for h in valid_facts_by_key[k].evidence_hashes:
                    if h not in ev_hashes:
                        ev_hashes.append(h)

            accepted.append(
                NightlyProposalDraft(
                    proposal_key=_proposal_key(
                        scope, "consolidate_summary", category, topic, ",".join(cited_keys)
                    ),
                    member_scope=scope,
                    kind="consolidate_summary",
                    category=category,
                    topic=topic,
                    title=title,
                    summary=summary,
                    source="local_qwen4",
                    cited_fact_keys=cited_keys,
                    evidence_hashes=tuple(ev_hashes),
                )
            )

        return accepted, rejected

    async def run(self, *, use_local_qwen4: bool = True) -> NightlyConsolidationReport:
        """Execute a read-only nightly consolidation pass and emit parent-reviewable proposals."""
        now_ts = int(self._clock())
        scopes, facts = _read_family_scopes_and_facts(self.db_path)
        evidence_groups = _read_ready_evidence_groups(
            self.db_path, min_distinct_evidence=self.min_distinct_evidence
        )
        all_scopes = sorted(set(scopes) | {str(g["member_scope"]) for g in evidence_groups})

        proposals = self._deterministic_proposals(
            facts=facts,
            evidence_groups=evidence_groups,
            now_ts=now_ts,
        )

        qwen4_used = False
        qwen4_degraded = False
        qwen4_reason = "skipped_by_flag"
        rejected_llm = 0

        if use_local_qwen4:
            ok, raw_items, reason = await self._call_local_qwen4(facts)
            qwen4_reason = reason
            if ok and raw_items:
                qwen4_used = True
                valid_map = {f.fact_key: f for f in facts}
                llm_drafts, rejected_llm = self._validate_llm_drafts(
                    raw_items, valid_facts_by_key=valid_map
                )
                seen_keys = {p.proposal_key for p in proposals}
                for d in llm_drafts:
                    if d.proposal_key not in seen_keys:
                        proposals.append(d)
                        seen_keys.add(d.proposal_key)
            elif not ok:
                qwen4_degraded = True

        report = NightlyConsolidationReport(
            ok=True,
            ran_at=now_ts,
            scopes_scanned=tuple(all_scopes),
            facts_scanned=len(facts),
            evidence_groups_scanned=len(evidence_groups),
            proposals=tuple(proposals),
            rejected_llm_drafts=rejected_llm,
            qwen4_used=qwen4_used,
            qwen4_degraded=qwen4_degraded,
            qwen4_reason=qwen4_reason,
            auto_writes_performed=0,
        )
        self._last_report = report
        return report


def _member_id_from_scope(scope: str) -> str:
    clean = (scope or "").strip()
    if clean.startswith("family:member:"):
        mid = clean[len("family:member:") :].strip()
        if mid:
            return mid
    if clean == "family:parent":
        return "parent"
    return "shared"


def enqueue_nightly_proposals(
    report: NightlyConsolidationReport,
    store: Any,
    *,
    max_pending_scan: int = 100,
) -> dict[str, Any]:
    """Explicitly enqueue nightly consolidation drafts into the parent `pending` proposal queue.

    This helper ONLY creates `status='pending'` rows in `HouseholdStore.proposals` and NEVER
    mutates `bitemporal_facts` or Agent-Bridge family memory directly. Duplicate pending drafts
    with the same `proposal_key` are skipped.
    """
    existing_pending = store.list_proposals(status="pending", limit=max_pending_scan)
    seen_keys: set[str] = set()
    for p in existing_pending:
        pkey = str((p.payload or {}).get("proposal_key") or "").strip()
        if pkey:
            seen_keys.add(pkey)

    enqueued_ids: list[int] = []
    skipped_duplicates = 0
    skipped_invalid = 0

    for draft in report.proposals:
        if (
            not draft.requires_parent_approval
            or draft.auto_applied
            or not is_valid_family_scope(draft.member_scope)
        ):
            skipped_invalid += 1
            continue
        if draft.proposal_key in seen_keys:
            skipped_duplicates += 1
            continue
        created = store.create_proposal(
            member_id=_member_id_from_scope(draft.member_scope),
            kind="family_memory",
            title=draft.title[:80],
            payload={
                "source": "nightly_consolidator",
                "nightly_kind": draft.kind,
                "proposal_key": draft.proposal_key,
                "scope": draft.member_scope,
                "category": draft.category,
                "topic": draft.topic,
                "content": draft.summary,
                "cited_fact_keys": list(draft.cited_fact_keys),
                "evidence_hashes": list(draft.evidence_hashes),
                "requires_parent_approval": True,
            },
            reason=f"夜间整理({draft.kind}/{draft.source})",
        )
        enqueued_ids.append(int(created.id))
        seen_keys.add(draft.proposal_key)

    return {
        "enqueued_count": len(enqueued_ids),
        "enqueued_ids": enqueued_ids,
        "skipped_duplicates": skipped_duplicates,
        "skipped_invalid": skipped_invalid,
        "auto_writes_performed": 0,
    }


__all__ = [
    "DEFAULT_LOCAL_QWEN4_MODEL",
    "DEFAULT_LOCAL_QWEN4_URL",
    "NightlyConsolidationReport",
    "NightlyFamilyMemoryConsolidator",
    "NightlyProposalDraft",
    "VALID_PROPOSAL_KINDS",
    "enqueue_nightly_proposals",
    "validate_local_qwen4_url",
]
