"""W3-INT wiring checks. Temporary stores only; no live household writes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import parent_headers
from server.app import RUNTIME, _skill_call_allowed, app
from server.bitemporal_memory import BitemporalFamilyMemory
from server.duflex_policy import SILENT_CARD_ONLY, choose_output_mode
from server.liveness import LivenessResult
from server import portrait


def test_unlocked_story_and_timeline_no_longer_500() -> None:
    client = TestClient(app, headers=parent_headers(), raise_server_exceptions=False)
    story = client.post(
        "/api/household/story/direct",
        json={"text": "从前有座山。\n小鸟：你好！", "title": "山中小鸟"},
    )
    assert story.status_code == 200
    body = story.json()
    assert body["ok"] is True
    assert body["note"] == body["degrade_reason"]
    assert body["segments"]

    timeline = client.get("/api/household/members/child/growth_timeline?limit=10")
    assert timeline.status_code == 200
    payload = timeline.json()
    assert payload["ok"] is True
    assert isinstance(payload["items"], list)
    assert len(payload["items"]) <= 10


def test_growth_timeline_limit_keeps_latest_items(tmp_path: Path) -> None:
    mem = BitemporalFamilyMemory(tmp_path / "growth.db")
    for idx, topic in enumerate(("恐龙", "天文", "科学"), start=1):
        ok, _key = mem.record_fact(
            scope="family:member:kid_int",
            category="interest",
            topic=topic,
            content=f"我喜欢{topic}",
            t_valid_from=1_700_000_000 + idx,
            now=1_700_000_000 + idx,
        )
        assert ok
    latest = mem.growth_timeline("family:member:kid_int", limit=2)
    assert [item.topic for item in latest] == ["天文", "科学"]


def test_liveness_failure_blocks_feature_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        portrait,
        "check_frame_liveness",
        lambda image, boxes: LivenessResult(False, "print", 0.1, 1.0, "print"),
    )
    faces = np.array([[10, 10, 90, 90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99]], dtype=np.float32)
    detector = Mock()
    detector.detect.return_value = (None, faces)
    engine = Mock()
    monkeypatch.setattr(portrait, "engines", lambda: (detector, engine))

    image = np.zeros((160, 160, 3), dtype=np.uint8)
    ok, encoded = __import__("cv2").imencode(".jpg", image)
    assert ok
    frame = portrait.VisionFrame(b64=__import__("base64").b64encode(encoded.tobytes()).decode("ascii"))
    assert portrait.extract_vectors(frame) == []
    engine.feature.assert_not_called()
    engine.alignCrop.assert_not_called()


def test_skill_applicability_falls_back_without_contract() -> None:
    assert _skill_call_allowed("立春的下一个节气是什么", public=True) is True
    assert _skill_call_allowed("今天天气怎么样", public=True) is True


def test_preference_questions_are_not_treated_as_evidence() -> None:
    from server.app import _looks_like_preference_statement

    assert _looks_like_preference_statement("我喜欢恐龙") is True
    assert _looks_like_preference_statement("请记住我喜欢太空") is True
    assert _looks_like_preference_statement("我最喜欢的太空故事是什么") is False
    assert _looks_like_preference_statement("我喜欢什么") is False


def test_game_and_homework_default_to_silent_cards() -> None:
    assert choose_output_mode("game_companion", role="child", game_context=True) == SILENT_CARD_ONLY
    assert choose_output_mode("homework", role="child", homework=True) == SILENT_CARD_ONLY
    assert RUNTIME.evidence.min_distinct_evidence == 2
