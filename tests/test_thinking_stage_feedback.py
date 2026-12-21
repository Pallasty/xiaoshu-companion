"""Tests for granular thinking-stage WS events and frontend thinking feedback hooks."""

from __future__ import annotations

from pathlib import Path

from server.app import _build_thinking_state_payload


def test_build_thinking_state_payload_stages_and_backends() -> None:
    hearing = _build_thinking_state_payload(3, stage="hearing", emotion="curious")
    assert hearing["type"] == "state"
    assert hearing["state"] == "thinking"
    assert hearing["stage"] == "hearing"
    assert hearing["turn_id"] == 3
    assert "听清" in hearing["stage_label"]
    assert "backend" not in hearing

    searching = _build_thinking_state_payload(4, stage="searching", emotion="curious", backend="local_qwen4")
    assert searching["stage"] == "searching"
    assert searching["backend"] == "local_qwen4"
    assert "查阅" in searching["stage_label"]

    local_deep = _build_thinking_state_payload(5, stage="deep_thinking", backend="local_qwen4")
    assert local_deep["stage"] == "deep_thinking"
    assert local_deep["backend"] == "local_qwen4"
    assert "本地深脑" in local_deep["stage_label"]

    cloud_deep = _build_thinking_state_payload(6, stage="deep_thinking", backend="codex_exec")
    assert cloud_deep["stage"] == "deep_thinking"
    assert cloud_deep["backend"] == "codex_exec"
    assert "云端大脑" in cloud_deep["stage_label"]

    organizing = _build_thinking_state_payload(7, stage="organizing", emotion="happy", backend="local_qwen4")
    assert organizing["stage"] == "organizing"
    assert "整理答案" in organizing["stage_label"]


def test_frontend_thinking_stage_hooks_present() -> None:
    root = Path(__file__).resolve().parent.parent / "web"
    html = (root / "index.html").read_text(encoding="utf-8")
    css = (root / "styles.css").read_text(encoding="utf-8")
    js = (root / "app.js").read_text(encoding="utf-8")

    assert 'id="stageMeta"' in html
    assert 'id="thinkingMotionSelect"' in html
    for stage in ("hearing", "searching", "deep_thinking", "organizing"):
        assert f'data-stage="{stage}"' in css
    assert "@keyframes thinkingShimmer" in css
    assert "data-thinking-motion" in css
    assert "applyThinkingMotionPreset" in js
    assert "stage_label" in js


def test_frontend_multi_role_themes_present() -> None:
    root = Path(__file__).resolve().parent.parent / "web"
    html = (root / "index.html").read_text(encoding="utf-8")
    css = (root / "styles.css").read_text(encoding="utf-8")
    js = (root / "app.js").read_text(encoding="utf-8")

    assert 'id="memberThemeSelect"' in html
    for theme in ("storybook", "sanctuary", "aurora", "warmtea"):
        assert f'value="{theme}"' in html
        assert f'body[data-theme="{theme}"]' in css
    assert "resolveAutoThemeForMember" in js
    assert "applyMemberTheme" in js

