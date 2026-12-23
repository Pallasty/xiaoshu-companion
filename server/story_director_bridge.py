"""Read-only bridge to Agent-Bridge `story-reader` cast archives + multi-voice picture-book director.

Design invariants:
- Strictly READ-ONLY against `story-reader` SQLite databases (`mode=ro`); never mutates or locks
  `story-reader` state directories.
- Gracefully degrades to Xiaoshu's built-in Kokoro/OmniVoice `AVAILABLE_VOICES` when `story-reader`
  is unconfigured, unavailable, or missing cast tables.
- Supports family-scoped persistent character voice bindings so recurring bedtime-story characters
  keep consistent voices across stories.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tts import AVAILABLE_VOICES

logger = logging.getLogger("xiaoshu.story_director_bridge")

NARRATOR_NAME = "旁白"
DEFAULT_NARRATOR_VOICE = "zf_xiaoxiao"
CHARACTER_VOICE_POOL: tuple[str, ...] = tuple(
    v for v in AVAILABLE_VOICES if v != DEFAULT_NARRATOR_VOICE
) or AVAILABLE_VOICES

MIN_SPEED = 0.85
MAX_SPEED = 1.25

# Match explicit script lines: "小熊：你好！" or "小熊：“你好！”"
_SCRIPT_LINE_RE = re.compile(
    r"^\s*([\u4e00-\u9fffA-Za-z0-9_·]{1,12})\s*[：:]\s*(.+?)\s*$"
)
# Match narrative speaker attribution before quotes: "小兔子笑着说：“我们走吧！”"
_QUOTE_ATTR_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9_·]{1,10}?)"
    r"(?:轻声|大声|开心地|笑着|小声|轻轻地|好奇地|着急地|温柔地|高兴地|惊讶地|慢慢地)?"
    r"(?:说道|说|问|问道|喊|喊道|答|答道|叫|叫道|笑道|唱|唱道)\s*[：:，,]?\s*"
    r"[“\"「『]([^”\"」』]+)[”\"」』]"
)
_BARE_QUOTE_RE = re.compile(r"[“\"「『]([^”\"」』]+)[”\"」』]")
_HEADING_RE = re.compile(r"^\s*(?:#{1,3}\s+|第[一二三四五六七八九十百0-9]+[章回节幕]\s*)(.+?)\s*$")


@dataclass(frozen=True)
class CastVoiceEntry:
    """Normalized read-only character voice binding."""

    name: str
    aliases: tuple[str, ...] = ()
    voice_id: str = DEFAULT_NARRATOR_VOICE
    external_voice_id: str | None = None
    voice_name: str = ""
    source: str = "builtin_fallback"  # "family_cast" | "story_reader" | "builtin_fallback"
    book_id: str = ""
    revision: int = 1

    def matches(self, speaker: str) -> bool:
        target = speaker.strip()
        if not target:
            return False
        if target == self.name:
            return True
        return target in self.aliases


@dataclass(frozen=True)
class StorySegment:
    """One playable narration/dialogue unit for Xiaoshu TTS."""

    index: int
    kind: str  # "heading" | "narration" | "dialogue"
    speaker: str
    text: str
    voice_id: str
    external_voice_id: str | None = None
    voice_source: str = "builtin_fallback"
    speed: float = 1.0
    pause_ms: int = 240

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "speaker": self.speaker,
            "text": self.text,
            "voice_id": self.voice_id,
            "external_voice_id": self.external_voice_id,
            "voice_source": self.voice_source,
            "speed": round(self.speed, 2),
            "pause_ms": self.pause_ms,
        }


@dataclass(frozen=True)
class StoryPlan:
    """Directed multi-voice picture-book playback plan."""

    title: str
    segments: tuple[StorySegment, ...]
    cast_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    degraded: bool = False
    degrade_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "segment_count": len(self.segments),
            "segments": [s.to_dict() for s in self.segments],
            "cast_summary": self.cast_summary,
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
        }


def _clamp_speed(speed: float) -> float:
    return max(MIN_SPEED, min(MAX_SPEED, round(float(speed), 2)))


def _deterministic_builtin_voice(speaker: str) -> str:
    """Assign a stable built-in Xiaoshu voice for a character name."""
    name = speaker.strip()
    if not name or name == NARRATOR_NAME:
        return DEFAULT_NARRATOR_VOICE
    # Gentle heuristic for common family/story archetypes before hash fallback
    if any(k in name for k in ("爸爸", "爷爷", "狮子", "大象", "熊", "老虎", "国王", "叔叔")):
        male_voices = [v for v in CHARACTER_VOICE_POOL if v.startswith("zm_")]
        if male_voices:
            idx = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % len(male_voices)
            return male_voices[idx]
    if any(k in name for k in ("妈妈", "奶奶", "姐姐", "阿姨", "公主", "兔子", "小鸟", "蝴蝶")):
        female_voices = [v for v in CHARACTER_VOICE_POOL if v.startswith("zf_")]
        if female_voices:
            idx = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % len(female_voices)
            return female_voices[idx]
    idx = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % len(CHARACTER_VOICE_POOL)
    return CHARACTER_VOICE_POOL[idx]


def _map_external_voice_to_builtin(external_voice_id: str, speaker: str) -> str:
    """Map a story-reader voice_id (`preset:<name>` / `voice:<id>`) to a playable local voice."""
    raw = (external_voice_id or "").strip()
    candidate = raw.split(":", 1)[1] if ":" in raw else raw
    if candidate in AVAILABLE_VOICES:
        return candidate
    return _deterministic_builtin_voice(speaker)


class StoryReaderArchiveReader:
    """Strictly read-only reader for `agent-bridge/apps/story-reader` SQLite cast archives."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path: Path | None = Path(db_path).expanduser() if db_path else None

    def load_cast(self, book_id: str | None = None) -> tuple[list[CastVoiceEntry], str]:
        """Return `(entries, degrade_reason)`. Never writes to or creates the DB."""
        if self.db_path is None:
            return [], "未配置 story-reader 档案库路径，已回退小舒内置声线"
        resolved = self.db_path.resolve()
        if not resolved.is_file():
            return [], f"story-reader 档案库不存在（{resolved.name}），已回退小舒内置声线"

        uri = f"file:{resolved.as_posix()}?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=1.5)) as conn:
                conn.row_factory = sqlite3.Row
                table_exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='book_cast_entries'"
                ).fetchone()
                if not table_exists:
                    return [], "story-reader 数据库缺少 book_cast_entries 表，已回退小舒内置声线"

                if book_id:
                    rows = conn.execute(
                        "SELECT id, book_id, name, aliases, voice_id, voice_name, revision "
                        "FROM book_cast_entries WHERE book_id=? ORDER BY created, rowid",
                        (book_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, book_id, name, aliases, voice_id, voice_name, revision "
                        "FROM book_cast_entries ORDER BY updated DESC, rowid DESC"
                    ).fetchall()

                entries: list[CastVoiceEntry] = []
                for row in rows:
                    name = str(row["name"] or "").strip()
                    if not name:
                        continue
                    try:
                        raw_aliases = json.loads(row["aliases"] or "[]")
                        aliases = tuple(
                            str(a).strip() for a in raw_aliases if isinstance(a, str) and str(a).strip()
                        )
                    except (ValueError, TypeError):
                        aliases = ()
                    ext_vid = str(row["voice_id"] or "").strip() or None
                    playable_vid = _map_external_voice_to_builtin(ext_vid or "", name)
                    entries.append(
                        CastVoiceEntry(
                            name=name,
                            aliases=aliases,
                            voice_id=playable_vid,
                            external_voice_id=ext_vid,
                            voice_name=str(row["voice_name"] or "").strip(),
                            source="story_reader",
                            book_id=str(row["book_id"] or ""),
                            revision=int(row["revision"] or 1),
                        )
                    )
                return entries, ""
        except sqlite3.Error as exc:
            logger.warning("Read-only story-reader cast load failed: %s", exc)
            return [], f"读取 story-reader 档案失败（{exc.__class__.__name__}），已回退小舒内置声线"


class FamilyCastRegistry:
    """In-memory or JSON-backed family character voice bindings (owned by Xiaoshu, not story-reader)."""

    def __init__(self, store_path: Path | str | None = None) -> None:
        self.store_path: Path | None = Path(store_path).expanduser() if store_path else None
        self._entries: dict[str, CastVoiceEntry] = {}
        if self.store_path and self.store_path.is_file():
            self._load_file()

    def _load_file(self) -> None:
        assert self.store_path is not None
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            voice_id = str(item.get("voice_id") or "").strip()
            if not name or voice_id not in AVAILABLE_VOICES:
                continue
            aliases = tuple(
                str(a).strip() for a in (item.get("aliases") or []) if isinstance(a, str) and str(a).strip()
            )
            self._entries[name] = CastVoiceEntry(
                name=name,
                aliases=aliases,
                voice_id=voice_id,
                external_voice_id=item.get("external_voice_id"),
                voice_name=str(item.get("voice_name") or voice_id),
                source="family_cast",
            )

    def bind(
        self,
        name: str,
        voice_id: str,
        *,
        aliases: list[str] | tuple[str, ...] = (),
        persist: bool = True,
    ) -> CastVoiceEntry:
        clean_name = name.strip()
        if not clean_name or len(clean_name) > 40:
            raise ValueError("角色名称需要 1 至 40 字")
        if voice_id not in AVAILABLE_VOICES:
            raise ValueError(f"不支持的本地声线: {voice_id}")
        clean_aliases = tuple(
            dict.fromkeys(a.strip() for a in aliases if isinstance(a, str) and 1 <= len(a.strip()) <= 40)
        )
        entry = CastVoiceEntry(
            name=clean_name,
            aliases=clean_aliases,
            voice_id=voice_id,
            voice_name=voice_id,
            source="family_cast",
        )
        self._entries[clean_name] = entry
        if persist and self.store_path is not None:
            self._save_file()
        return entry

    def _save_file(self) -> None:
        assert self.store_path is not None
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "name": e.name,
                "aliases": list(e.aliases),
                "voice_id": e.voice_id,
                "external_voice_id": e.external_voice_id,
                "voice_name": e.voice_name,
            }
            for e in self._entries.values()
        ]
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def match(self, speaker: str) -> CastVoiceEntry | None:
        for entry in self._entries.values():
            if entry.matches(speaker):
                return entry
        return None

    def list_entries(self) -> list[CastVoiceEntry]:
        return list(self._entries.values())


def _suggest_speed_and_pause(kind: str, text: str, base_speed: float) -> tuple[float, int]:
    """Compute gentle, child-friendly speed and trailing pause for a story segment."""
    if kind == "heading":
        return _clamp_speed(base_speed * 0.94), 480
    if kind == "dialogue":
        if "！" in text or "!" in text:
            return _clamp_speed(base_speed * 1.05), 260
        if "？" in text or "?" in text:
            return _clamp_speed(base_speed * 1.02), 300
        return _clamp_speed(base_speed * 1.0), 240
    return _clamp_speed(base_speed * 0.96), 320


def _split_line_to_units(line: str) -> list[tuple[str, str, str]]:
    """Parse one non-empty story line into `(kind, speaker, text)` tuples."""
    heading_match = _HEADING_RE.match(line)
    if heading_match:
        return [("heading", NARRATOR_NAME, line.lstrip("#").strip())]

    units: list[tuple[str, str, str]] = []
    pos = 0
    for match in _QUOTE_ATTR_RE.finditer(line):
        start, end = match.span()
        if start > pos:
            prefix = line[pos:start].strip()
            if prefix:
                units.append(("narration", NARRATOR_NAME, prefix))
        speaker = match.group(1).strip() or "角色"
        quote_start = match.start(2) - 1
        lead = line[start:quote_start].strip()
        if lead:
            units.append(("narration", NARRATOR_NAME, lead))
        utterance = match.group(2).strip()
        if utterance:
            units.append(("dialogue", speaker, utterance))
        pos = end

    if units:
        tail = line[pos:].strip()
        if tail:
            units.append(("narration", NARRATOR_NAME, tail))
        return units

    script_match = _SCRIPT_LINE_RE.match(line)
    if script_match:
        speaker, utterance = script_match.group(1).strip(), script_match.group(2).strip()
        utterance = utterance.strip("“”\"「」『』")
        if utterance:
            kind = "narration" if speaker == NARRATOR_NAME else "dialogue"
            return [(kind, speaker, utterance)]

    # Bare quoted dialogue without explicit speaker attribution
    bare_matches = list(_BARE_QUOTE_RE.finditer(line))
    if bare_matches:
        for match in bare_matches:
            start, end = match.span()
            if start > pos:
                prefix = line[pos:start].strip()
                if prefix:
                    units.append(("narration", NARRATOR_NAME, prefix))
            utterance = match.group(1).strip()
            if utterance:
                units.append(("dialogue", "角色", utterance))
            pos = end
        tail = line[pos:].strip()
        if tail:
            units.append(("narration", NARRATOR_NAME, tail))
        return units

    return [("narration", NARRATOR_NAME, line.strip())]


class StoryDirectorBridge:
    """Multi-character picture-book director bridging `story-reader` archives and Xiaoshu TTS."""

    def __init__(
        self,
        *,
        story_reader_db: Path | str | None = None,
        family_cast: FamilyCastRegistry | None = None,
        base_speed: float = 0.96,
    ) -> None:
        self.archive_reader = StoryReaderArchiveReader(story_reader_db)
        self.family_cast = family_cast or FamilyCastRegistry()
        self.base_speed = _clamp_speed(base_speed)

    def _resolve_voice(
        self,
        speaker: str,
        archive_entries: list[CastVoiceEntry],
    ) -> tuple[str, str | None, str]:
        fam = self.family_cast.match(speaker)
        if fam is not None:
            return fam.voice_id, fam.external_voice_id, "family_cast"
        for entry in archive_entries:
            if entry.matches(speaker):
                return entry.voice_id, entry.external_voice_id, "story_reader"
        return _deterministic_builtin_voice(speaker), None, "builtin_fallback"

    def direct_story(
        self,
        text: str,
        *,
        title: str = "睡前小故事",
        book_id: str | None = None,
        max_chars: int = 6000,
    ) -> StoryPlan:
        """Convert a short children's story into a multi-voice `StoryPlan`."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("故事文本不能为空")
        if len(clean_text) > max_chars:
            raise ValueError(f"故事文本超过上限（最多 {max_chars} 字）")

        archive_entries, degrade_reason = self.archive_reader.load_cast(book_id=book_id)
        degraded = bool(degrade_reason)

        segments: list[StorySegment] = []
        cast_summary: dict[str, dict[str, Any]] = {}
        idx = 0

        for raw_line in clean_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            for kind, speaker, unit_text in _split_line_to_units(line):
                voice_id, ext_voice_id, source = self._resolve_voice(speaker, archive_entries)
                speed, pause_ms = _suggest_speed_and_pause(kind, unit_text, self.base_speed)
                segments.append(
                    StorySegment(
                        index=idx,
                        kind=kind,
                        speaker=speaker,
                        text=unit_text,
                        voice_id=voice_id,
                        external_voice_id=ext_voice_id,
                        voice_source=source,
                        speed=speed,
                        pause_ms=pause_ms,
                    )
                )
                cast_summary[speaker] = {
                    "voice_id": voice_id,
                    "external_voice_id": ext_voice_id,
                    "voice_source": source,
                }
                idx += 1

        return StoryPlan(
            title=title.strip() or "睡前小故事",
            segments=tuple(segments),
            cast_summary=cast_summary,
            degraded=degraded,
            degrade_reason=degrade_reason,
        )
