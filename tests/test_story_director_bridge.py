"""Isolated unit tests for `server/story_director_bridge.py` (W5)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from server.story_director_bridge import (
    DEFAULT_NARRATOR_VOICE,
    MAX_SPEED,
    MIN_SPEED,
    FamilyCastRegistry,
    StoryDirectorBridge,
)
from server.tts import AVAILABLE_VOICES


def _make_story_reader_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """CREATE TABLE book_cast_entries(
                id TEXT PRIMARY KEY, book_id TEXT NOT NULL, name TEXT NOT NULL,
                aliases TEXT NOT NULL, voice_id TEXT NOT NULL, voice_name TEXT NOT NULL,
                reference_sha256 TEXT, revision INTEGER NOT NULL, source TEXT NOT NULL,
                source_book_sha256 TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO book_cast_entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "e1",
                "book-forest",
                "小熊",
                json.dumps(["棕熊宝宝", "熊熊"], ensure_ascii=False),
                "preset:zm_yunxi",
                "zm_yunxi",
                None,
                2,
                "{}",
                "sha-book",
                1.0,
                2.0,
            ),
        )
        conn.execute(
            "INSERT INTO book_cast_entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "e2",
                "book-forest",
                "小兔子",
                json.dumps(["小白兔"], ensure_ascii=False),
                "voice:custom-rabbit-01",
                "兔子自定义声线",
                "abc123",
                1,
                "{}",
                "sha-book",
                1.0,
                2.0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_story_director_reads_story_reader_cast_readonly_and_maps_aliases(tmp_path: Path) -> None:
    db_path = tmp_path / "library.sqlite"
    _make_story_reader_db(db_path)
    before_bytes = db_path.read_bytes()

    bridge = StoryDirectorBridge(story_reader_db=db_path)
    story = (
        "# 第一章 森林早晨\n"
        "清晨的露珠挂在草叶上。\n"
        "棕熊宝宝笑着说：“今天天气真好呀！”\n"
        "小白兔：我们去采蘑菇吧？\n"
    )
    plan = bridge.direct_story(story, title="森林早晨", book_id="book-forest")

    assert plan.degraded is False
    assert plan.degrade_reason == ""
    assert db_path.read_bytes() == before_bytes  # strictly read-only

    kinds = [s.kind for s in plan.segments]
    assert "heading" in kinds
    assert "narration" in kinds
    assert "dialogue" in kinds

    bear_seg = next(s for s in plan.segments if s.speaker == "棕熊宝宝")
    assert bear_seg.voice_id == "zm_yunxi"
    assert bear_seg.external_voice_id == "preset:zm_yunxi"
    assert bear_seg.voice_source == "story_reader"
    assert MIN_SPEED <= bear_seg.speed <= MAX_SPEED

    rabbit_seg = next(s for s in plan.segments if s.speaker == "小白兔")
    assert rabbit_seg.voice_id in AVAILABLE_VOICES
    assert rabbit_seg.external_voice_id == "voice:custom-rabbit-01"
    assert rabbit_seg.voice_source == "story_reader"


def test_family_cast_registry_overrides_archive_and_persists_across_stories(tmp_path: Path) -> None:
    db_path = tmp_path / "library.sqlite"
    _make_story_reader_db(db_path)
    cast_json = tmp_path / "family_cast.json"

    reg = FamilyCastRegistry(store_path=cast_json)
    reg.bind("小熊", "zm_yunjian", aliases=["熊熊"])

    # Reload from disk to verify cross-story persistence
    reg2 = FamilyCastRegistry(store_path=cast_json)
    bridge = StoryDirectorBridge(story_reader_db=db_path, family_cast=reg2)
    plan = bridge.direct_story("熊熊：晚安，月亮！", title="晚安")

    assert len(plan.segments) == 1
    seg = plan.segments[0]
    assert seg.voice_id == "zm_yunjian"
    assert seg.voice_source == "family_cast"

    with pytest.raises(ValueError):
        reg2.bind("坏角色", "not_a_real_voice")


def test_graceful_degradation_when_story_reader_missing_or_corrupt(tmp_path: Path) -> None:
    # Missing file
    bridge_missing = StoryDirectorBridge(story_reader_db=tmp_path / "does_not_exist.sqlite")
    plan = bridge_missing.direct_story("从前有座山。\n小鸟：叽叽喳喳！")
    assert plan.degraded is True
    assert "不存在" in plan.degrade_reason
    assert len(plan.segments) == 2
    assert plan.segments[0].voice_id == DEFAULT_NARRATOR_VOICE
    assert plan.segments[1].voice_id in AVAILABLE_VOICES

    # Corrupt file
    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_bytes(b"not a valid sqlite database")
    bridge_corrupt = StoryDirectorBridge(story_reader_db=corrupt)
    plan2 = bridge_corrupt.direct_story("“你好呀！”")
    assert plan2.degraded is True
    assert len(plan2.segments) == 1
    assert plan2.segments[0].kind == "dialogue"


def test_story_director_rejects_empty_or_oversized_input() -> None:
    bridge = StoryDirectorBridge()
    with pytest.raises(ValueError):
        bridge.direct_story("   ")
    with pytest.raises(ValueError):
        bridge.direct_story("啊" * 101, max_chars=100)
