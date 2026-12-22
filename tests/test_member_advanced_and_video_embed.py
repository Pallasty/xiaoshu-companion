"""Tests for member-scoped advanced policies and inline video embed/thumbnail extraction."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server.app import RUNTIME, _effective_member_advanced_policy, app
from server.cn_search import extract_video_embed_info, filter_card_links


def test_member_advanced_policy_isolation_and_gate() -> None:
    client = TestClient(app)

    # Without unlock token, updating member policy must be rejected
    r_denied = client.post(
        "/api/parent/advanced/member_policies/child",
        json={"tts_engine_mode": "dual_story"},
    )
    assert r_denied.status_code == 403

    tok, _ = RUNTIME.issue_advanced_token("dad")
    # Configure child independently: dual_story TTS, attempt to set cursor_cli -> clamped to local_qwen4
    r_child = client.post(
        "/api/parent/advanced/member_policies/child",
        headers={"X-Advanced-Token": tok},
        json={
            "cloud_backend": "cursor_cli",
            "tts_engine_mode": "dual_story",
            "cloud_turn_budget": 15,
            "vision_cloud_consent": False,
            "codex_sandbox_mode": "workspace-write",
        },
    )
    assert r_child.status_code == 200
    cp = r_child.json()["policy"]
    assert cp["cloud_backend"] == "local_qwen4"
    assert cp["resolved_cloud_backend"] == "local_qwen4"
    assert cp["tts_engine_mode"] == "dual_story"
    assert cp["resolved_tts_engine_mode"] == "dual_story"
    assert cp["cloud_turn_budget"] == 15
    assert cp["codex_sandbox_mode"] == "read-only"

    # Configure dad independently: codex_exec + kokoro + workspace-write
    r_dad = client.post(
        "/api/parent/advanced/member_policies/dad",
        headers={"X-Advanced-Token": tok},
        json={
            "cloud_backend": "codex_exec",
            "tts_engine_mode": "kokoro",
            "codex_sandbox_mode": "workspace-write",
            "codex_trust_mcp": True,
        },
    )
    assert r_dad.status_code == 200
    dp = r_dad.json()["policy"]
    assert dp["resolved_cloud_backend"] == "codex_exec"
    assert dp["resolved_tts_engine_mode"] == "kokoro"
    assert dp["codex_sandbox_mode"] == "workspace-write"
    assert dp["codex_trust_mcp"] is True

    # Verify GET endpoint reflects both isolated policies without bleeding into each other
    r_list = client.get("/api/parent/advanced/member_policies")
    assert r_list.status_code == 200
    policies = r_list.json()["policies"]
    assert policies["child"]["resolved_cloud_backend"] == "local_qwen4"
    assert policies["child"]["resolved_tts_engine_mode"] == "dual_story"
    assert policies["dad"]["resolved_cloud_backend"] == "codex_exec"
    assert policies["dad"]["resolved_tts_engine_mode"] == "kokoro"

    # Even if global backend switches to cursor_cli, child stays safely on local_qwen4 while desktop_agent_enabled=False
    prev_global = RUNTIME.controls.cloud_backend
    try:
        RUNTIME.controls.cloud_backend = "cursor_cli"
        eff_child = _effective_member_advanced_policy("child", "小朋友", "child")
        assert eff_child["desktop_agent_enabled"] is False
        assert eff_child["resolved_cloud_backend"] == "local_qwen4"
    finally:
        RUNTIME.controls.cloud_backend = prev_global

    # Parent explicitly enables desktop_agent_enabled for child to learn coding
    r_child_code = client.post(
        "/api/parent/advanced/member_policies/child",
        headers={"X-Advanced-Token": tok},
        json={
            "desktop_agent_enabled": True,
            "cloud_backend": "cursor_cli",
            "cursor_exec_mode": "ask",
            "codex_sandbox_mode": "read-only",
        },
    )
    assert r_child_code.status_code == 200
    cp2 = r_child_code.json()["policy"]
    assert cp2["desktop_agent_enabled"] is True
    assert cp2["resolved_cloud_backend"] == "cursor_cli"
    assert cp2["cursor_exec_mode"] == "ask"

    # Turning the switch back off immediately restores read-only / local_qwen4 protection
    r_child_off = client.post(
        "/api/parent/advanced/member_policies/child",
        headers={"X-Advanced-Token": tok},
        json={"desktop_agent_enabled": False},
    )
    assert r_child_off.status_code == 200
    cp3 = r_child_off.json()["policy"]
    assert cp3["desktop_agent_enabled"] is False
    assert cp3["resolved_cloud_backend"] == "local_qwen4"
    assert cp3["codex_sandbox_mode"] == "read-only"


def test_video_embed_and_thumbnail_passthrough() -> None:
    bili_embed, _ = extract_video_embed_info("https://www.bilibili.com/video/BV1ab411c7mD")
    assert bili_embed == "https://player.bilibili.com/player.html?bvid=BV1ab411c7mD&page=1&high_quality=1&danmaku=0"

    yt_embed, yt_thumb = extract_video_embed_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert yt_embed == "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ"
    assert yt_thumb == "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg"

    filtered = filter_card_links(
        [
            {
                "title": "圆珠笔是怎么发明的",
                "url": "https://www.bilibili.com/video/BV1ab411c7mD",
                "kind": "video",
                "thumb": "//i0.hdslb.com/bfs/archive/demo.jpg",
            },
            {
                "title": "圆珠笔原理百科",
                "url": "https://baike.baidu.com/item/圆珠笔",
                "kind": "article",
            },
        ],
        allow_cn=True,
        allow_overseas=False,
    )
    assert len(filtered) == 2
    assert filtered[0]["embed_url"].startswith("https://player.bilibili.com/player.html?bvid=BV1ab411c7mD")
    assert filtered[0]["thumb"] == "https://i0.hdslb.com/bfs/archive/demo.jpg"
    assert "embed_url" not in filtered[1]
