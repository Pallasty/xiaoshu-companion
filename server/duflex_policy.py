"""DuFlex output-mode policy: when Xiaoshu should speak, show a silent card, or stay quiet.

Pure functions only. No I/O, no database, no network. Wave 3A delivers this module so
W3-INT can later consult it before TTS; silent cards never grant extra access.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

OutputMode = Literal["speak_and_card", "silent_card_only", "stay_silent"]

SPEAK_AND_CARD: OutputMode = "speak_and_card"
SILENT_CARD_ONLY: OutputMode = "silent_card_only"
STAY_SILENT: OutputMode = "stay_silent"

OUTPUT_MODES: frozenset[str] = frozenset({SPEAK_AND_CARD, SILENT_CARD_ONLY, STAY_SILENT})

CREATIVE_WHITELIST: frozenset[str] = frozenset(
    {
        "import_copy",
        "crop",
        "deshadow_brighten",
        "export_growth_card",
    }
)

TIMELINE_PUBLIC_FIELDS: tuple[str, ...] = (
    "category",
    "topic",
    "status",
    "t_valid_from",
    "t_valid_until",
)

_BIOMETRIC_KEYS: frozenset[str] = frozenset(
    {
        "content",
        "embedding",
        "embeddings",
        "face",
        "face_vector",
        "voiceprint",
        "voice_vector",
        "portrait",
        "biometric",
        "biometrics",
        "template",
        "templates",
    }
)

_GAME_SCENES: frozenset[str] = frozenset(
    {
        "game",
        "game_companion",
        "gaming",
        "prism",
        "prism_optics",
        "lampgarden",
        "xi_deng_pu",
    }
)
_HOMEWORK_SCENES: frozenset[str] = frozenset(
    {
        "homework",
        "homework_vision",
        "look_at_homework",
        "homework_look",
        "作业",
        "看图作业",
    }
)
_LEARNING_STUCK_SCENES: frozenset[str] = frozenset(
    {
        "learning_stuck",
        "child_stuck",
        "stuck",
        "卡壳",
        "学习卡壳",
    }
)
_QUIET_SCENES: frozenset[str] = frozenset(
    {
        "quiet",
        "sleep",
        "night",
        "do_not_disturb",
        "dnd",
        "安静",
    }
)
_PUBLIC_CHAT_SCENES: frozenset[str] = frozenset(
    {
        "",
        "public_chat",
        "chat",
        "idle",
        "greeting",
        "闲聊",
        "公开闲聊",
    }
)


def _norm(value: str | None) -> str:
    return str(value or "").strip().lower()


def is_creative_action_allowed(action: str | None) -> bool:
    """Fail-closed whitelist for the four child-safe creative studio actions."""
    return _norm(action) in CREATIVE_WHITELIST


def choose_output_mode(
    scene: str,
    *,
    role: str,
    game_context: bool = False,
    homework: bool = False,
    user_override: str | None = None,
) -> OutputMode:
    """Choose speak/card/silence for one turn.

    Defaults:
    - game companion and homework look-at-image -> silent_card_only
    - child learning stuck -> speak_and_card (card first, then short speech)
    - public chat -> speak_and_card
    - quiet / night -> stay_silent

    ``user_override`` may select one of the three modes, but never skips child
    guardrails or the personal lock. Callers must still enforce those gates.
    """
    override = _norm(user_override) if user_override is not None else ""
    if override:
        if override in OUTPUT_MODES:
            return override  # type: ignore[return-value]
        # Unknown override is ignored; fall through to scene defaults.

    scene_key = _norm(scene)
    role_key = _norm(role)

    if game_context or scene_key in _GAME_SCENES:
        return SILENT_CARD_ONLY
    if homework or scene_key in _HOMEWORK_SCENES:
        return SILENT_CARD_ONLY
    if scene_key in _QUIET_SCENES:
        return STAY_SILENT
    if scene_key in _LEARNING_STUCK_SCENES:
        # Card first, then a short spoken hint. Mode stays speak_and_card so
        # pedagogy / personal-lock checks still run before any audio.
        _ = role_key  # role is accepted for future per-role tuning; child is the default path
        return SPEAK_AND_CARD
    if scene_key in _PUBLIC_CHAT_SCENES or not scene_key:
        return SPEAK_AND_CARD
    return SPEAK_AND_CARD


def presentation_steps(
    scene: str,
    *,
    role: str,
    game_context: bool = False,
    homework: bool = False,
    user_override: str | None = None,
) -> tuple[str, ...]:
    """Ordered presentation for the chosen mode.

    Learning-stuck returns ``("card", "short_speech")``. Game/homework return
    ``("card",)``. Public chat returns ``("card", "speech")``.
    """
    mode = choose_output_mode(
        scene,
        role=role,
        game_context=game_context,
        homework=homework,
        user_override=user_override,
    )
    if mode == STAY_SILENT:
        return ()
    if mode == SILENT_CARD_ONLY:
        return ("card",)
    scene_key = _norm(scene)
    if scene_key in _LEARNING_STUCK_SCENES and _norm(user_override) not in OUTPUT_MODES:
        return ("card", "short_speech")
    return ("card", "speech")


def should_auto_speak(mode: str) -> bool:
    """Silent cards and stay-silent never auto-play TTS."""
    return _norm(mode) == SPEAK_AND_CARD


def access_gates_still_apply(mode: str) -> bool:
    """Silent cards never bypass child guardrails or the personal lock."""
    _ = mode
    return True


def private_content_allowed(
    mode: str,
    *,
    personal_unlocked: bool,
    child_guard_passed: bool = True,
) -> bool:
    """Private member content stays locked unless both gates pass.

    Choosing ``silent_card_only`` does not relax either gate.
    """
    if not access_gates_still_apply(mode):
        return False
    if not personal_unlocked:
        return False
    if not child_guard_passed:
        return False
    return _norm(mode) != STAY_SILENT


def sanitize_timeline_item(item: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only parent-panel growth fields. Drop content and biometric keys."""
    raw = dict(item or {})
    cleaned: dict[str, Any] = {}
    for key in TIMELINE_PUBLIC_FIELDS:
        if key in raw:
            cleaned[key] = raw[key]
    for banned in _BIOMETRIC_KEYS:
        cleaned.pop(banned, None)
    return cleaned


def timeline_items_for_display(items: list[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    return [sanitize_timeline_item(item) for item in (items or [])]


def normalize_story_plan_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize a story/direct response for the picture-book panel.

    Accepts either ``note`` or ``degrade_reason``. Degraded plans still return
    playable segments so reading can continue with builtin voices.
    """
    raw = dict(payload or {})
    segments_in = raw.get("segments") or []
    segments: list[dict[str, Any]] = []
    if isinstance(segments_in, list):
        for idx, seg in enumerate(segments_in):
            if not isinstance(seg, Mapping):
                continue
            segments.append(
                {
                    "index": int(seg.get("index", idx)),
                    "kind": str(seg.get("kind") or "narration"),
                    "speaker": str(seg.get("speaker") or "旁白"),
                    "text": str(seg.get("text") or ""),
                    "voice_id": str(seg.get("voice_id") or ""),
                    "voice_source": str(seg.get("voice_source") or ""),
                    "speed": seg.get("speed", 1.0),
                    "pause_ms": seg.get("pause_ms", 240),
                }
            )
    note = str(raw.get("note") or raw.get("degrade_reason") or "").strip()
    degraded = bool(raw.get("degraded"))
    return {
        "ok": bool(raw.get("ok", True)) and bool(segments),
        "title": str(raw.get("title") or "家庭绘本"),
        "degraded": degraded,
        "note": note or ("已回退小舒内置声线，仍可继续阅读。" if degraded else ""),
        "segments": segments,
    }


def timeline_view_model(
    *,
    unlocked: bool,
    status_code: int,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Parent-panel timeline view. 403 / locked never returns other members' items."""
    if not unlocked or int(status_code) == 403:
        return {
            "ok": False,
            "locked": True,
            "items": [],
            "message": "需要家长解锁后才能查看成长时间轴。未展示任何成员记录。",
        }
    raw = dict(payload or {})
    if int(status_code) >= 400 or raw.get("ok") is False:
        return {
            "ok": False,
            "locked": False,
            "items": [],
            "message": str(raw.get("error") or "无法读取成长时间轴。"),
        }
    items = timeline_items_for_display(raw.get("items") if isinstance(raw.get("items"), list) else [])
    if not items:
        return {
            "ok": True,
            "locked": False,
            "items": [],
            "message": "这位成员还没有成长记录。",
        }
    return {
        "ok": True,
        "locked": False,
        "items": items,
        "message": f"共 {len(items)} 条。只显示类别、主题、状态与时间。",
    }
