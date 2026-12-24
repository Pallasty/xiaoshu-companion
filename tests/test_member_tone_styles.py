"""Unit tests for per-member role-based tone presets (6 styles + custom note)."""

from __future__ import annotations

from pathlib import Path

from server.household_store import (
    HouseholdStore,
    VALID_TONE_STYLES,
    default_ai_prefs_for_member,
    default_tone_style_for_member,
    sanitize_ai_prefs,
)
from server.router import (
    CognitiveRouter,
    TONE_STYLE_PRESETS,
    TurnInput,
    _format_tone_prompt_block,
    resolve_tone_style,
    tone_timeout_reply,
)


def test_all_six_tone_presets_registered():
    expected = {
        "child_playful",
        "family_helper",
        "study_coach",
        "gentle_elegant",
        "pro_neutral",
        "polite_guest",
    }
    assert set(VALID_TONE_STYLES) == expected
    assert set(TONE_STYLE_PRESETS.keys()) == expected
    for style in VALID_TONE_STYLES:
        p = TONE_STYLE_PRESETS[style]
        assert p["label"]
        assert p["fast_guidance"]
        assert p["cloud_guidance"]
        assert p["handoff_example"]
        assert p["timeout_reply"]


def test_default_tone_style_by_member_and_role():
    assert default_tone_style_for_member("child", "child", "小朋友") == "child_playful"
    assert default_tone_style_for_member("m_17044ae", "child", "庚熹") == "child_playful"
    assert default_tone_style_for_member("mom", "parent", "妈妈") == "family_helper"
    assert default_tone_style_for_member("dad", "parent", "爸爸") == "pro_neutral"
    assert default_tone_style_for_member("m_170ab32", "parent", "Cedric") == "pro_neutral"
    assert default_tone_style_for_member("guest", "guest", "访客") == "polite_guest"


def test_sanitize_ai_prefs_validates_tone_and_custom_note(tmp_path: Path):
    base = default_ai_prefs_for_member("mom", "parent", "妈妈")
    assert base["tone_style"] == "family_helper"

    cleaned = sanitize_ai_prefs(
        {"tone_style": "gentle_elegant", "custom_tone_note": "请少用感叹号\n多用温和短句" + "x" * 200},
        member_id="mom",
        role="parent",
        display_name="妈妈",
    )
    assert cleaned["tone_style"] == "gentle_elegant"
    assert "\n" not in cleaned["custom_tone_note"]
    assert len(cleaned["custom_tone_note"]) == 120

    invalid = sanitize_ai_prefs(
        {"tone_style": "nonexistent_style"},
        member_id="dad",
        role="parent",
        display_name="爸爸",
    )
    assert invalid["tone_style"] == "pro_neutral"

    store = HouseholdStore(tmp_path / "household.db")
    store.set_member_ai_prefs(
        "mom",
        {"tone_style": "gentle_elegant", "custom_tone_note": "晚上聊天更轻柔一些"},
    )
    mom = store.get_member("mom")
    assert mom is not None
    prefs = mom.effective_ai_prefs()
    assert prefs["tone_style"] == "gentle_elegant"
    assert prefs["custom_tone_note"] == "晚上聊天更轻柔一些"


def test_prompt_and_timeout_respect_tone_style():
    cedric_turn = TurnInput(
        text="检查一下显卡超时原因",
        member_id="m_170ab32",
        member_name="Cedric",
        member_role="parent",
        avatar_name="星核",
        avatar_persona="你此刻以“星核”极光精灵形象陪伴大家",
        tone_style="pro_neutral",
        custom_tone_note="直接给排查命令和结论",
    )
    assert resolve_tone_style(cedric_turn) == "pro_neutral"
    block = _format_tone_prompt_block(cedric_turn, for_fast=False)
    assert "专业中性" in block
    assert "直接给排查命令和结论" in block
    assert "极光精灵" not in block
    assert "小树先陪你聊点别的" not in tone_timeout_reply(cedric_turn)

    msgs = CognitiveRouter._build_cloud_messages(cedric_turn, "tech_diag")
    sys_content = msgs[0]["content"]
    assert "专业中性" in sys_content
    assert "给小朋友听" not in sys_content

    mom_turn = TurnInput(
        text="帮我规划下周末亲子阅读",
        member_id="mom",
        member_name="妈妈",
        member_role="parent",
        avatar_name="青韵",
        avatar_persona="你此刻以“青韵”国风小精灵形象陪伴大家",
        tone_style="gentle_elegant",
    )
    mom_block = _format_tone_prompt_block(mom_turn, for_fast=True)
    assert "温柔优雅" in mom_block
    assert "青韵" in mom_block
    assert "请稍候片刻" in mom_block

    child_turn = TurnInput(
        text="为什么天空是蓝色的",
        member_id="m_17044ae",
        member_name="庚熹",
        member_role="child",
    )
    assert resolve_tone_style(child_turn) == "child_playful"
    assert "小树" in tone_timeout_reply(child_turn)


def test_family_daily_mode_decouples_l0_from_guest_and_l2():
    from server.app import SessionRecord

    s_parent = SessionRecord(session_id="s1", member_id="m_170ab32", member_name="Cedric", member_role="parent")
    s_child = SessionRecord(session_id="s2", member_id="m_17044ae", member_name="庚熹", member_role="child")
    s_guest = SessionRecord(session_id="s3", member_id="guest", member_name="访客", member_role="guest")

    # Strict default (family_daily_mode=False) blocks all unauthorized sessions
    assert not s_parent.daily_access(family_daily_mode=False)
    assert not s_child.daily_access(family_daily_mode=False)
    assert not s_guest.daily_access(family_daily_mode=False)

    # Family daily mode (L0) enables household members without elevating authorized() or unlocking guest
    assert s_parent.daily_access(family_daily_mode=True)
    assert s_child.daily_access(family_daily_mode=True)
    assert not s_guest.daily_access(family_daily_mode=True)
    assert not s_parent.authorized()
    assert not s_child.authorized()

