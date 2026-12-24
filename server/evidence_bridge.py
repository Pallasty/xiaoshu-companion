"""Wave 3D bridge: evidence-backed preference proposals and Skill-V applicability.

Isolated module. Wraps ``EvidenceAccumulator.observe`` and
``SkillContractStore.filter_applicable``. Never writes family preferences,
never persists model free text, and never changes live routing by itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .bitemporal_memory import EvidenceAccumulator, EvidenceVerdict
from .memory_policy import RECALL_TOPIC, durable_fact, memory_mode
from .skill_catalog import identify_skill
from .skill_contracts import SkillContractStore

_EXPLICIT_PREFIX = re.compile(r"^(?:请|请你|帮我|请帮我)?(?:记住|记下|记一下)[，,：: ]*")
_LEARNING_CUE = re.compile(r"学|练")


@dataclass(frozen=True)
class PreferenceEvidenceDecision:
    """Proposal-only outcome. ``writes_memory`` is always False."""

    accepted: bool
    promote: bool
    writes_memory: bool
    distinct_count: int
    canonical_fact: str
    canonical_request: str
    proposal: str
    reason: str
    evidence: EvidenceVerdict | None = None


def infer_preference_category(utterance: str) -> str:
    """Map a closed-topic utterance onto EvidenceAccumulator categories."""
    return "learning" if _LEARNING_CUE.search(utterance or "") else "interest"


def _explicit_remember_requested(utterance: str) -> bool:
    clean = (utterance or "").strip().rstrip("。！!")
    _body, count = _EXPLICIT_PREFIX.subn("", clean)
    return count > 0


def _closed_topic(utterance: str) -> str:
    clean = (utterance or "").strip().rstrip("。！!")
    body, _count = _EXPLICIT_PREFIX.subn("", clean)
    topics = RECALL_TOPIC.findall(body)
    return topics[0] if len(topics) == 1 else ""


def _remember_proposal(canonical_fact: str) -> str:
    request = "记住" + canonical_fact if canonical_fact else "记住我喜欢科学"
    return f"还没保存。如果这是你的长期偏好，请明确说“{request}”。"


def _canonical_request(canonical_fact: str) -> str:
    return ("记住" + canonical_fact) if canonical_fact else ""


def observe_preference_evidence(
    accumulator: EvidenceAccumulator,
    *,
    scope: str,
    role: str,
    mode: object,
    utterance: str,
    category: str | None = None,
    now: int | None = None,
) -> PreferenceEvidenceDecision:
    """Wrap EvidenceAccumulator.observe and return a non-writing proposal.

    Child ``explicit`` mode never promotes, even if evidence later accumulates.
    Parent ``stable`` mode may return a promotion candidate only after the
    accumulator reports enough distinct first-person quotes, and only when the
    existing ``durable_fact`` policy accepts the canonical closed-topic fact.
    """
    policy = memory_mode(mode, role)
    resolved_category = category or infer_preference_category(utterance)
    verdict = accumulator.observe(
        scope=scope,
        role=role,
        mode=mode,
        category=resolved_category,
        utterance=utterance,
        now=now,
    )

    if policy == "history_only" or not verdict.accepted:
        if verdict.reason == "explicit_request_required":
            topic = _closed_topic(utterance)
            canonical = ""
            if topic:
                canonical = (
                    f"我在学习{topic}" if resolved_category == "learning" else f"我喜欢{topic}"
                )
            return PreferenceEvidenceDecision(
                accepted=False,
                promote=False,
                writes_memory=False,
                distinct_count=0,
                canonical_fact=canonical,
                canonical_request=_canonical_request(canonical),
                proposal=_remember_proposal(canonical) if canonical else "",
                reason="explicit_request_required",
                evidence=verdict,
            )
        return PreferenceEvidenceDecision(
            accepted=False,
            promote=False,
            writes_memory=False,
            distinct_count=verdict.distinct_count,
            canonical_fact="",
            canonical_request="",
            proposal="",
            reason=verdict.reason,
            evidence=verdict,
        )

    canonical = verdict.canonical_fact
    request = _canonical_request(canonical)
    durable_ok = bool(durable_fact(canonical, role, mode) or durable_fact(request, role, mode))

    # Child default explicit: evidence may accumulate, but never auto-write.
    if policy == "explicit" or role == "child":
        proposal = ""
        reason = "explicit_request_required"
        if not _explicit_remember_requested(utterance):
            proposal = _remember_proposal(canonical)
        elif verdict.ready_for_promotion:
            reason = "explicit_path_required"
        return PreferenceEvidenceDecision(
            accepted=True,
            promote=False,
            writes_memory=False,
            distinct_count=verdict.distinct_count,
            canonical_fact=canonical,
            canonical_request=request,
            proposal=proposal,
            reason=reason,
            evidence=verdict,
        )

    if not verdict.ready_for_promotion:
        return PreferenceEvidenceDecision(
            accepted=True,
            promote=False,
            writes_memory=False,
            distinct_count=verdict.distinct_count,
            canonical_fact=canonical,
            canonical_request=request,
            proposal="",
            reason=verdict.reason,
            evidence=verdict,
        )

    if not durable_ok:
        return PreferenceEvidenceDecision(
            accepted=True,
            promote=False,
            writes_memory=False,
            distinct_count=verdict.distinct_count,
            canonical_fact="",
            canonical_request="",
            proposal="",
            reason="durable_fact_rejected",
            evidence=verdict,
        )

    return PreferenceEvidenceDecision(
        accepted=True,
        promote=True,
        writes_memory=False,
        distinct_count=verdict.distinct_count,
        canonical_fact=canonical,
        canonical_request=request,
        proposal="",
        reason="ready_for_promotion",
        evidence=verdict,
    )


def skill_is_applicable(
    store: SkillContractStore | None,
    skill_id: str,
    text: str,
    *,
    public: bool = False,
    now: int | None = None,
) -> bool:
    """Return whether ``skill_id`` may run for ``text``.

    When an active contract exists, ``SkillContractStore.filter_applicable`` is
    authoritative. When no contract is published, fall back to the live
    ``identify_skill`` matcher so the three shipped skills stay reachable.
    """
    if store is not None:
        contract, reason = store.filter_applicable(skill_id, text, public=public, now=now)
        if reason != "no_active_contract":
            return contract is not None
    request = identify_skill(text)
    return request is not None and request.skill == skill_id
