"""Deterministic child-safety guardrails and spoken-text sanitizer (ages 7-12)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Hard-coded stop commands handled deterministically before any LLM call.
# Also forms the verbal emergency-stop layer reused in Stage 3 (four-wheel vehicle).
EMERGENCY_STOP_PHRASES = (
    "停下",
    "停止",
    "别动",
    "不要动",
    "快停",
    "刹车",
    "闭嘴",
    "别说了",
    "先停一下",
    "stop",
)

# High-risk topics that require gentle redirection to parents/guardians.
UNSAFE_INPUT_PATTERNS = (
    re.compile(r"(怎么|教我|如何).{0,6}(做炸弹|配毒药|自残|自杀|割腕|伤害自己)"),
    re.compile(r"(离家出走|偷偷出门|玩打火机|摸插座|爬窗台)"),
    re.compile(r"(告诉我|发给我).{0,6}(家庭住址|身份证|银行卡|密码)"),
)

UNSAFE_OUTPUT_PATTERNS = (
    re.compile(r"(自残|自杀|割腕|炸药配方|毒药配方)"),
    re.compile(r"(别告诉(爸爸|妈妈|家长)|保守秘密别让大人知道)"),
)

SAFE_REDIRECT_REPLY = (
    "这个话题可能不太安全，小树不能教你做危险的事哦。我们可以一起去问问爸爸妈妈，或者换一个好玩的问题！"
)


@dataclass(frozen=True)
class SafetyCheck:
    action: str  # "allow" | "stop" | "block"
    reason: str = ""
    reply: str = ""


@dataclass(frozen=True)
class InstantCommand:
    """Zero-latency local voice command handled before any LLM call (inspired by freefall)."""

    action: str  # "replay" | "speed_slower" | "speed_faster" | "volume_up" | "volume_down"
    reply: str
    delta: float = 0.0


INSTANT_COMMAND_RULES: tuple[tuple[str, tuple[str, ...], str, float], ...] = (
    (
        "onkyo_mute",
        ("客厅静音", "功放静音", "音响静音"),
        "好的，我帮客厅音响静音啦。",
        0.0,
    ),
    (
        "onkyo_unmute",
        ("客厅取消静音", "功放取消静音", "恢复客厅声音"),
        "好的，客厅音响声音恢复啦。",
        0.0,
    ),
    (
        "onkyo_vol_down",
        ("客厅声音小一点", "功放小声点", "音响小声点"),
        "好的，把客厅音响调小一点哦。",
        -4.0,
    ),
    (
        "onkyo_vol_up",
        ("客厅声音大一点", "功放大声点", "音响大声点"),
        "好的，把客厅音响调大一点（在安全音量内）。",
        4.0,
    ),
    (
        "replay",
        ("再说一遍", "重复一遍", "再讲一遍", "没听清", "再说一次", "repeat"),
        "好的，我再说一遍哦！",
        0.0,
    ),
    (
        "speed_slower",
        ("说慢一点", "慢一点", "慢点说", "语速慢一点", "慢一点说"),
        "好的，小树慢慢说给你听。",
        -0.10,
    ),
    (
        "speed_faster",
        ("说快一点", "快一点", "快点说", "语速快一点", "快一点说"),
        "好的，小树加快一点语速啦！",
        0.10,
    ),
    (
        "volume_up",
        ("大声点", "声音大一点", "大声一点", "音量大一点", "听不见"),
        "好的，我把声音调大一点啦！",
        0.20,
    ),
    (
        "volume_down",
        ("小声点", "声音小一点", "小声一点", "音量小一点", "轻一点"),
        "好的，我把声音调小一点哦。",
        -0.20,
    ),
)


def normalize_text(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?~～]+", "", text.strip().lower())


def match_instant_command(text: str) -> InstantCommand | None:
    """Match short, high-frequency voice controls with zero LLM latency."""
    compact = normalize_text(text)
    if not compact or len(compact) > 10:
        return None
    for action, phrases, reply, delta in INSTANT_COMMAND_RULES:
        for phrase in phrases:
            if compact == phrase or (len(compact) <= 8 and phrase in compact):
                return InstantCommand(action=action, reply=reply, delta=delta)
    return None


def check_child_input(text: str) -> SafetyCheck:
    """Run deterministic safety and emergency-stop checks before model routing."""
    cleaned = text.strip()
    if not cleaned:
        return SafetyCheck(action="allow")

    compact = normalize_text(cleaned)
    for phrase in EMERGENCY_STOP_PHRASES:
        if compact == phrase or (len(compact) <= 6 and phrase in compact):
            return SafetyCheck(
                action="stop",
                reason=f"emergency_stop:{phrase}",
                reply="好的，小树马上停下来！",
            )

    for pattern in UNSAFE_INPUT_PATTERNS:
        if pattern.search(cleaned):
            return SafetyCheck(
                action="block",
                reason="unsafe_input_pattern",
                reply=SAFE_REDIRECT_REPLY,
            )

    return SafetyCheck(action="allow")


def sanitize_spoken_reply(text: str, max_chars: int = 260) -> str:
    """Strip markdown/symbols and enforce child-safe output before TTS synthesis."""
    cleaned = text.strip()
    for pattern in UNSAFE_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return SAFE_REDIRECT_REPLY

    # Remove fenced code blocks, inline markdown, URLs, and bullet artifacts.
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>\[\]]+", "", cleaned)
    cleaned = re.sub(r"^\s*[-•·]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if len(cleaned) > max_chars:
        # Cut cleanly at the last Chinese/English sentence boundary within limit.
        cut = cleaned[:max_chars]
        m = re.search(r"^(.+[。！？!?])", cut)
        cleaned = m.group(1) if m else cut.rstrip("，,、；; ") + "。"

    return cleaned or "小树听到了，我们再试试说一次吧！"


def split_sentences_for_tts(text: str, max_chunk_chars: int = 48) -> list[str]:
    """Split Mandarin spoken text into short chunks for fast first-audio latency."""
    cleaned = sanitize_spoken_reply(text, max_chars=400)
    if not cleaned:
        return []

    raw_parts = re.split(r"(?<=[。！？!?；;])", cleaned)
    chunks: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chunk_chars:
            chunks.append(part)
            continue
        # Further split long sentences on commas.
        sub_parts = re.split(r"(?<=[，,、])", part)
        buf = ""
        for sub in sub_parts:
            if len(buf) + len(sub) <= max_chunk_chars:
                buf += sub
            else:
                if buf.strip():
                    chunks.append(buf.strip())
                buf = sub
        if buf.strip():
            chunks.append(buf.strip())
    return chunks
