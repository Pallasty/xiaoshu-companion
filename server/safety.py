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

# Broad Unicode emoji/pictograph/variation-selector pattern for clean TTS input.
_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"  # chess, symbols & pictographs ext-A
    "\u2600-\u26FF"          # misc symbols (sun, cloud, etc.)
    "\u2700-\u27BF"          # dingbats
    "\uFE0E\uFE0F"           # variation selectors
    "\u200D"                 # zero-width joiner
    "\u20E3"                 # combining enclosing keycap
    "]+",
    flags=re.UNICODE,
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


def _normalize_chinese_spoken_forms(text: str) -> str:
    """Convert dates, times, temperatures, percentages, and pause marks to natural Mandarin speech."""
    def _fmt_date(m: re.Match[str]) -> str:
        year, month, day = m.group(1), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year}年{month}月{day}日"
        return m.group(0)

    text = re.sub(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", _fmt_date, text)

    def _fmt_time(m: re.Match[str]) -> str:
        hour, minute = int(m.group(1)), int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour}点" if minute == 0 else f"{hour}点{minute}分"
        return m.group(0)

    text = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?::\d{2})?(?!\d)", _fmt_time, text)

    def _fmt_temp(m: re.Match[str]) -> str:
        sign, num = m.group(1), m.group(2)
        prefix = "零下" if sign == "-" else ""
        return f"{prefix}{num}摄氏度"

    text = re.sub(r"(-?)(\d+(?:\.\d+)?)\s*(?:℃|°[Cc])", _fmt_temp, text)

    def _fmt_pct(m: re.Match[str]) -> str:
        sign, num = m.group(1), m.group(2)
        prefix = "负" if sign == "-" else ""
        return f"{prefix}百分之{num}"

    text = re.sub(r"(-?)(\d+(?:\.\d+)?)%", _fmt_pct, text)

    # Natural pause punctuation: ellipsis and dashes -> spoken pauses
    text = re.sub(r"(?:……+|\.{3,})(?=\s*$)", "。", text)
    text = re.sub(r"(?:……+|\.{3,})", "，", text)
    text = re.sub(r"(?:——+|--+)", "，", text)

    # Collapse redundant punctuation (e.g., "，，" or "。，")
    text = re.sub(r"([，,、；;]){2,}", r"\1", text)
    text = re.sub(r"([。！？!?])[，,、；;]+", r"\1", text)
    return text


def sanitize_spoken_reply(text: str, max_chars: int = 260) -> str:
    """Strip markdown/symbols/emojis, normalize spoken forms, and enforce child-safe output."""
    cleaned = text.strip()
    for pattern in UNSAFE_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return SAFE_REDIRECT_REPLY

    # Strip model reasoning blocks (<think>...</think>) and any stray think tags
    # before markdown cleanup removes '>' (which would leave '<think </think').
    cleaned = re.sub(r"<think\b[^>]*>[\s\S]*?</think\s*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?think\b(?:\s*[^>]*>|)", "", cleaned, flags=re.IGNORECASE)
    # Remove fenced code blocks first.
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    # Convert Markdown images and links: ![alt](url) -> alt, [label](url) -> label.
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # Remove remaining bare URLs.
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    # Strip emojis & variation selectors cleanly.
    cleaned = _EMOJI_RE.sub("", cleaned)
    # Strip markdown formatting tokens (including strikethrough ~ / ~~).
    cleaned = re.sub(r"[`*_#>\[\]~～]+", "", cleaned)
    cleaned = re.sub(r"^\s*[-•·]\s*", "", cleaned, flags=re.MULTILINE)
    # Normalize numbers, units, dates/times, and pause punctuation for natural TTS.
    cleaned = _normalize_chinese_spoken_forms(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        m = re.search(r"^(.+[。！？!?])", cut)
        cleaned = m.group(1) if m else cut.rstrip("，,、；; ") + "。"

    return cleaned or "小树听到了，我们再试试说一次吧！"


def _split_long_piece(piece: str, max_chunk_chars: int) -> list[str]:
    """Split an over-long sentence on commas/colons, falling back to hard slices."""
    if len(piece) <= max_chunk_chars:
        return [piece]

    sub_parts = re.split(r"(?<=[，,、：:])", piece)
    out: list[str] = []
    buf = ""
    for sub in sub_parts:
        if not sub:
            continue
        if len(sub) > max_chunk_chars:
            if buf.strip():
                out.append(buf.strip())
                buf = ""
            s = sub.strip()
            for i in range(0, len(s), max_chunk_chars):
                part = s[i : i + max_chunk_chars].strip()
                if part:
                    out.append(part)
            continue
        if len(buf) + len(sub) <= max_chunk_chars:
            buf += sub
        else:
            if buf.strip():
                out.append(buf.strip())
            buf = sub
    if buf.strip():
        out.append(buf.strip())
    return out


def split_sentences_for_tts(
    text: str,
    max_chunk_chars: int = 40,
    *,
    first_chunk_max_chars: int | None = None,
) -> list[str]:
    """Split Mandarin spoken text into natural, well-sized chunks for smooth TTS phrasing.

    When `first_chunk_max_chars` is set (e.g. 18 for OmniVoice), only the first spoken chunk
    is bounded on clause boundaries (`，,、：:`) so playback starts sooner while subsequent
    chunks keep natural phrasing and pre-synthesize in parallel.
    """
    cleaned = sanitize_spoken_reply(text, max_chars=400)
    if not cleaned:
        return []

    raw_parts = re.split(r"(?<=[。！？!?；;])", cleaned)
    pieces: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        pieces.extend(_split_long_piece(part, max_chunk_chars))

    if first_chunk_max_chars is not None and first_chunk_max_chars > 0 and pieces:
        head = pieces[0]
        if len(head) > first_chunk_max_chars:
            head_parts = _split_long_piece(head, first_chunk_max_chars)
            pieces = head_parts + pieces[1:]

    if len(pieces) <= 1:
        return pieces

    # Merge consecutive short sentences (e.g. "好的！" + "我们开始吧。") up to ~30-40 chars
    # so Kokoro synthesizes natural continuous phrasing instead of choppy micro-clips.
    # If `first_chunk_max_chars` is active, keep the first chunk isolated for low TTFA.
    merge_target = min(max_chunk_chars, 36)
    short_threshold = min(14, max_chunk_chars // 2)
    keep_first_isolated = first_chunk_max_chars is not None and first_chunk_max_chars > 0
    merged: list[str] = []
    for idx, piece in enumerate(pieces):
        if not merged or (keep_first_isolated and idx == 1):
            merged.append(piece)
            continue
        prev = merged[-1]
        combined_len = len(prev) + len(piece)
        if combined_len <= max_chunk_chars and (
            len(prev) <= short_threshold
            or len(piece) <= short_threshold
            or combined_len <= merge_target
        ):
            merged[-1] = prev + piece
        else:
            merged.append(piece)

    return merged
