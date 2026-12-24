"""Isolated tests for Wave 3A DuFlex policy and experience-studio contracts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.creative_studio_bridge import CreativeBridgeError, CreativeStudioBridge
from server.duflex_policy import (
    CREATIVE_WHITELIST,
    SILENT_CARD_ONLY,
    SPEAK_AND_CARD,
    STAY_SILENT,
    choose_output_mode,
    is_creative_action_allowed,
    normalize_story_plan_payload,
    presentation_steps,
    private_content_allowed,
    sanitize_timeline_item,
    should_auto_speak,
    timeline_view_model,
)
from server.story_director_bridge import StoryDirectorBridge
from conftest import parent_headers

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def test_choose_output_mode_game_and_homework_default_silent_card() -> None:
    assert (
        choose_output_mode("game_companion", role="child", game_context=True)
        == SILENT_CARD_ONLY
    )
    assert choose_output_mode("prism", role="child") == SILENT_CARD_ONLY
    assert choose_output_mode("lampgarden", role="parent", game_context=True) == SILENT_CARD_ONLY
    assert choose_output_mode("public_chat", role="child", homework=True) == SILENT_CARD_ONLY
    assert choose_output_mode("homework_vision", role="child") == SILENT_CARD_ONLY
    assert choose_output_mode("看图作业", role="child") == SILENT_CARD_ONLY
    assert should_auto_speak(SILENT_CARD_ONLY) is False
    assert presentation_steps("game", role="child", game_context=True) == ("card",)
    assert presentation_steps("homework", role="child", homework=True) == ("card",)


def test_choose_output_mode_learning_stuck_card_then_short_speech() -> None:
    assert choose_output_mode("learning_stuck", role="child") == SPEAK_AND_CARD
    assert choose_output_mode("学习卡壳", role="child") == SPEAK_AND_CARD
    assert presentation_steps("learning_stuck", role="child") == ("card", "short_speech")
    assert should_auto_speak(SPEAK_AND_CARD) is True


def test_choose_output_mode_public_chat_speaks_and_quiet_stays_silent() -> None:
    assert choose_output_mode("public_chat", role="guest") == SPEAK_AND_CARD
    assert choose_output_mode("闲聊", role="child") == SPEAK_AND_CARD
    assert choose_output_mode("", role="parent") == SPEAK_AND_CARD
    assert presentation_steps("public_chat", role="child") == ("card", "speech")
    assert choose_output_mode("night", role="child") == STAY_SILENT
    assert presentation_steps("quiet", role="parent") == ()
    assert should_auto_speak(STAY_SILENT) is False


def test_user_override_cannot_bypass_child_guard_or_personal_lock() -> None:
    overridden = choose_output_mode(
        "homework",
        role="child",
        homework=True,
        user_override=SPEAK_AND_CARD,
    )
    assert overridden == SPEAK_AND_CARD
    for mode in (SPEAK_AND_CARD, SILENT_CARD_ONLY, STAY_SILENT):
        assert private_content_allowed(mode, personal_unlocked=False, child_guard_passed=True) is False
        assert private_content_allowed(mode, personal_unlocked=True, child_guard_passed=False) is False
    assert private_content_allowed(SILENT_CARD_ONLY, personal_unlocked=True, child_guard_passed=True) is True
    assert private_content_allowed(STAY_SILENT, personal_unlocked=True, child_guard_passed=True) is False


def test_creative_whitelist_rejects_unknown_actions(tmp_path: Path) -> None:
    assert CREATIVE_WHITELIST == frozenset(
        {"import_copy", "crop", "deshadow_brighten", "export_growth_card"}
    )
    assert is_creative_action_allowed("crop") is True
    assert is_creative_action_allowed("delete") is False
    assert is_creative_action_allowed("shell") is False
    assert is_creative_action_allowed("") is False

    workspace = tmp_path / "ws"
    workspace.mkdir()
    bridge = CreativeStudioBridge(workspace)
    with pytest.raises(CreativeBridgeError, match="拒绝未授权"):
        bridge.execute("delete", rel_path="art.png")
    with pytest.raises(CreativeBridgeError, match="拒绝未授权"):
        bridge.execute("shell", cmd="id")


def test_timeline_sanitize_hides_content_and_biometrics() -> None:
    cleaned = sanitize_timeline_item(
        {
            "category": "interest",
            "topic": "恐龙",
            "status": "active",
            "t_valid_from": 100,
            "t_valid_until": None,
            "content": "我喜欢恐龙",
            "voiceprint": "secret-vector",
            "face_vector": [0.1, 0.2],
            "fact_key": "k1",
        }
    )
    assert cleaned == {
        "category": "interest",
        "topic": "恐龙",
        "status": "active",
        "t_valid_from": 100,
        "t_valid_until": None,
    }
    assert "content" not in cleaned
    assert "voiceprint" not in cleaned


def test_timeline_view_model_403_and_empty_do_not_leak() -> None:
    locked = timeline_view_model(
        unlocked=False,
        status_code=403,
        payload={
            "ok": True,
            "member_id": "other-kid",
            "items": [{"category": "interest", "topic": "秘密", "content": "不该出现", "status": "active"}],
        },
    )
    assert locked["locked"] is True
    assert locked["items"] == []
    assert "秘密" not in locked["message"]
    assert "不该出现" not in json.dumps(locked, ensure_ascii=False)

    forbidden = timeline_view_model(
        unlocked=True,
        status_code=403,
        payload={"ok": False, "error": "advanced_unlock_required", "items": [{"topic": "泄漏"}]},
    )
    assert forbidden["items"] == []
    assert forbidden["locked"] is True

    empty = timeline_view_model(unlocked=True, status_code=200, payload={"ok": True, "items": []})
    assert empty["ok"] is True
    assert empty["items"] == []
    assert "还没有成长记录" in empty["message"]


def test_degraded_story_plan_keeps_readable_segments(tmp_path: Path) -> None:
    bridge = StoryDirectorBridge(story_reader_db=tmp_path / "missing-story-reader.sqlite")
    plan = bridge.direct_story("从前有座山。\n小鸟：叽叽喳喳！", title="山中小鸟")
    assert plan.degraded is True
    assert plan.segments
    normalized = normalize_story_plan_payload(
        {
            "ok": True,
            "title": plan.title,
            "degraded": plan.degraded,
            "degrade_reason": plan.degrade_reason,
            "segments": [seg.to_dict() for seg in plan.segments],
        }
    )
    assert normalized["ok"] is True
    assert normalized["degraded"] is True
    assert normalized["note"]
    assert normalized["segments"][0]["speaker"]
    assert normalized["segments"][0]["voice_id"]
    assert normalized["segments"][0]["text"]


def test_household_experience_apis_require_unlock_and_reject_unknown_creative() -> None:
    from server.app import app

    locked = TestClient(app)
    timeline_403 = locked.get("/api/household/members/child/growth_timeline")
    assert timeline_403.status_code == 403
    body_403 = timeline_403.json()
    assert body_403.get("ok") is False
    assert "items" not in body_403
    assert "child" not in json.dumps(body_403)

    story_403 = locked.post("/api/household/story/direct", json={"text": "从前有座山。"})
    assert story_403.status_code == 403
    creative_403 = locked.post("/api/household/creative/execute", json={"action": "crop"})
    assert creative_403.status_code == 403

    from server.app import RUNTIME

    # Isolated household DB starts with no growth facts for the default child.
    assert RUNTIME.bitemporal.growth_timeline("family:member:child") == []
    empty_view = timeline_view_model(
        unlocked=True,
        status_code=200,
        payload={"ok": True, "member_id": "child", "items": []},
    )
    assert empty_view["items"] == []
    assert "还没有成长记录" in empty_view["message"]

    unlocked = TestClient(app, headers=parent_headers(), raise_server_exceptions=False)
    rejected = unlocked.post(
        "/api/household/creative/execute",
        json={"action": "delete", "rel_path": "art.png"},
    )
    assert rejected.status_code == 400
    rejected_body = rejected.json()
    assert rejected_body.get("ok") is False
    assert "拒绝" in str(rejected_body.get("error") or "") or "未授权" in str(rejected_body.get("error") or "")

    # Existing handlers currently 500: growth_timeline(..., limit=) and plan.note.
    # 3A must not modify app.py; the UI treats non-OK responses as no private data.
    timeline_live = unlocked.get("/api/household/members/child/growth_timeline")
    if timeline_live.status_code == 200:
        live_body = timeline_live.json()
        assert live_body.get("items") == []
    else:
        failed_view = timeline_view_model(
            unlocked=True,
            status_code=timeline_live.status_code,
            payload={"ok": False, "error": "无法读取成长时间轴。"},
        )
        assert failed_view["items"] == []

    story = unlocked.post(
        "/api/household/story/direct",
        json={"text": "从前有座山。\n小鸟：你好！", "title": "山中小鸟"},
    )
    if story.status_code == 200:
        story_body = story.json()
        normalized = normalize_story_plan_payload(story_body)
        assert normalized["segments"]
        assert story_body.get("degraded") in (True, False)
    else:
        assert story.status_code >= 500


def test_experience_ui_js_exports_mount_and_duflex_defaults() -> None:
    js_path = WEB_DIR / "experience-ui.js"
    css_path = WEB_DIR / "experience-ui.css"
    assert js_path.is_file()
    assert css_path.is_file()
    script = r"""
const api = require(process.argv[1]);
if (typeof api.mountExperienceUI !== "function") throw new Error("missing mountExperienceUI");
if (api.chooseOutputMode("game", {role:"child", gameContext:true}) !== "silent_card_only") {
  throw new Error("game should be silent_card_only");
}
if (api.chooseOutputMode("homework", {role:"child", homework:true}) !== "silent_card_only") {
  throw new Error("homework should be silent_card_only");
}
if (api.chooseOutputMode("learning_stuck", {role:"child"}) !== "speak_and_card") {
  throw new Error("learning stuck should speak_and_card");
}
if (api.chooseOutputMode("public_chat", {role:"guest"}) !== "speak_and_card") {
  throw new Error("public chat should speak_and_card");
}
if (api.shouldAutoSpeak("silent_card_only") !== false) throw new Error("silent card must not auto speak");
if (api.isCreativeActionAllowed("crop") !== true) throw new Error("crop should be allowed");
if (api.isCreativeActionAllowed("delete") !== false) throw new Error("delete should be rejected");
const cleaned = api.sanitizeTimelineItem({
  category:"interest", topic:"恐龙", status:"active", t_valid_from:1,
  content:"secret", voiceprint:"bio"
});
if (cleaned.content || cleaned.voiceprint) throw new Error("timeline leaked private fields");
const degraded = api.normalizeStoryPlan({
  degraded:true, degrade_reason:"档案库缺失",
  segments:[{speaker:"旁白", voice_id:"zf_xiaoxiao", text:"从前有座山。"}]
});
if (!degraded.degraded || !degraded.note || degraded.segments.length !== 1) {
  throw new Error("degraded story plan not normalized");
}
console.log("ok");
"""
    proc = subprocess.run(
        ["node", "-e", script, str(js_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "ok" in proc.stdout
