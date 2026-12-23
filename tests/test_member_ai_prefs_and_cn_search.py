"""Tests for per-member AI reasoning/input/web preferences and domestic CN video/link search."""
from __future__ import annotations

from conftest import parent_headers
import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.cloud_agent import HostToolExecutor
from server.cn_search import (
    _extract_search_keyword,
    filter_card_links,
    is_pad_accessible_cn_url,
)
from server.household_store import HouseholdStore
from server.router import CardPayload, RouteDecision, parse_cloud_decision


def test_default_ai_prefs_and_clamping_persistence(tmp_path: Path):
    store = HouseholdStore(tmp_path / "prefs.db")
    members = {m.member_id: m.to_dict() for m in store.list_members()}

    # Mom defaults to deep reasoning, long recording (60s), long input (900), web & CN video links ON
    mom = members["mom"]["ai_prefs"]
    assert mom["max_record_s"] == 60
    assert mom["max_input_chars"] == 900
    assert mom["reasoning_depth"] == "deep"
    assert mom["web_search_enabled"] is True
    assert mom["recommend_links_enabled"] is True

    # Child defaults to kid-safe concise settings with web/links OFF
    child = members["child"]["ai_prefs"]
    assert child["max_record_s"] == 20
    assert child["max_input_chars"] == 240
    assert child["web_search_enabled"] is False
    assert child["recommend_links_enabled"] is False

    # Clamping & persistence
    updated = store.set_member_ai_prefs(
        "mom",
        {
            "max_record_s": 999,
            "max_input_chars": 5000,
            "reasoning_depth": "deep",
            "web_search_enabled": True,
            "recommend_links_enabled": True,
            "cn_video_sites": ["bilibili", "youtube", "cctv"],
        },
    )
    assert updated is not None
    p = updated.effective_ai_prefs()
    assert p["max_record_s"] == 90
    assert p["max_input_chars"] == 1500
    assert p["cn_video_sites"] == ["bilibili", "cctv"]

    # Reload from SQLite
    reloaded = HouseholdStore(tmp_path / "prefs.db").get_member("mom")
    assert reloaded is not None
    assert reloaded.effective_ai_prefs()["max_record_s"] == 90


def test_cn_url_filter_blocks_youtube_and_x_allows_domestic():
    # Blocked overseas / unsafe links
    for bad in (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/abc123",
        "https://x.com/user/status/123",
        "https://twitter.com/user/status/123",
        "https://www.instagram.com/p/abc/",
        "https://www.tiktok.com/@test/video/1",
        "https://www.reddit.com/r/science/",
        "https://en.wikipedia.org/wiki/Photosynthesis",
        "javascript:alert(1)",
    ):
        assert not is_pad_accessible_cn_url(bad), f"Should block {bad}"

    # Allowed domestic CN sites
    for good in (
        "https://www.bilibili.com/video/BV1xx411c7mD",
        "https://www.zhihu.com/question/123456",
        "https://baike.baidu.com/item/%E5%85%89%E5%90%88%E4%BD%9C%E7%94%A8",
        "https://tv.cctv.com/2026/01/01/VIDE123.shtml",
        "https://www.ixigua.com/1234567890",
        "https://www.kepuchina.cn/article/articleinfo?business_type=100",
    ):
        assert is_pad_accessible_cn_url(good), f"Should allow {good}"

    raw_links = [
        {"title": "YouTube Video", "url": "https://www.youtube.com/watch?v=123", "kind": "video"},
        {"title": "X Post", "url": "https://x.com/elonmusk/status/1", "kind": "article"},
        {"title": "光合作用科普动画", "url": "https://www.bilibili.com/video/BV1ab411c7mD", "kind": "video", "meta": "05:20"},
        {"title": "知乎深度解答", "url": "https://www.zhihu.com/question/999", "kind": "article"},
    ]
    cleaned = filter_card_links(raw_links)
    assert len(cleaned) == 2
    assert cleaned[0]["site"] == "B站" and cleaned[0]["kind"] == "video"
    assert cleaned[1]["site"] == "知乎" and cleaned[1]["kind"] == "article"

    assert _extract_search_keyword("你好小树，帮我查一下维生素D和钙片什么时候吃吸收最好？") == "维生素D和钙片什么时候吃吸收最好"


def test_parse_cloud_decision_filters_overseas_card_links_and_respects_deep_length():
    raw_json = """
    {
      "emotion": "curious",
      "reply": "维生素D是脂溶性维生素，随餐或饭后服用吸收率更高，搭配适量钙剂和日照效果更好。",
      "card_kind": "summary",
      "card_title": "维生素D服用建议",
      "card_points": ["随餐服用更利于脂溶性吸收", "成人日常补充建议遵医嘱"],
      "card_links": [
        {"title": "Blocked YT", "url": "https://youtu.be/abc", "kind": "video"},
        {"title": "B站营养师科普", "url": "https://www.bilibili.com/video/BV1test123", "site": "B站", "kind": "video", "meta": "06:15"}
      ]
    }
    """
    dec = parse_cloud_decision(raw_json, 320, "local_qwen4", max_reply_chars=400)
    assert dec.card is not None
    assert len(dec.card.links) == 1
    assert dec.card.links[0]["url"] == "https://www.bilibili.com/video/BV1test123"


def test_host_tool_executor_cn_search_gating():
    async def _run():
        child_exec = HostToolExecutor(
            ab=None,
            store=None,
            home_gateway=None,
            member_id="child",
            member_role="child",
            ai_prefs={"web_search_enabled": False, "recommend_links_enabled": False},
        )
        assert "cn_web_video_search" not in {t["function"]["name"] for t in child_exec.available_tools()}
        r, st = await child_exec.execute("cn_web_video_search", {"query": "光合作用"})
        assert not r["ok"] and st.status == "rejected"

        mom_exec = HostToolExecutor(
            ab=None,
            store=None,
            home_gateway=None,
            member_id="mom",
            member_role="parent",
            ai_prefs={"web_search_enabled": True, "recommend_links_enabled": True},
        )
        assert "cn_web_video_search" in {t["function"]["name"] for t in mom_exec.available_tools()}

    asyncio.run(_run())


def test_mom_deep_turn_attaches_cn_video_and_article_links_over_ws(tmp_path: Path, monkeypatch):
    tmp_store = HouseholdStore(tmp_path / "mom_ws.db")
    monkeypatch.setattr(RUNTIME, "store", tmp_store)

    # REST update works
    client = TestClient(app, headers=parent_headers())
    r = client.post(
        "/api/household/members/mom/ai_prefs",
        json={"max_record_s": 75, "max_input_chars": 1000, "reasoning_depth": "deep", "web_search_enabled": True, "recommend_links_enabled": True},
    )
    assert r.status_code == 200
    assert r.json()["ai_prefs"]["max_record_s"] == 75

    async def fake_cn_search(query, **kwargs):
        return {
            "ok": True,
            "keyword": query[:20],
            "videos": [{"title": "B站科普：骨质疏松怎么补钙", "url": "https://www.bilibili.com/video/BV1demo999", "site": "B站", "kind": "video", "meta": "营养科 · 07:12"}],
            "articles": [{"title": "丁香医生：科学补钙指南", "url": "https://dxy.com/article/123", "site": "丁香医生", "kind": "article", "meta": "权威科普"}],
            "links": [
                {"title": "B站科普：骨质疏松怎么补钙", "url": "https://www.bilibili.com/video/BV1demo999", "site": "B站", "kind": "video", "meta": "营养科 · 07:12"},
                {"title": "丁香医生：科学补钙指南", "url": "https://dxy.com/article/123", "site": "丁香医生", "kind": "article", "meta": "权威科普"},
            ],
        }

    async def fake_fast_decide(turn_in):
        # Even if 2B tries local, mom's deep preference promotes long knowledge questions (>=20 chars) to deep brain!
        return RouteDecision(route="local", emotion="happy", reply="简单回答", card=None, cloud_reason="", elapsed_ms=10, source="mi50_fast", target_tier="fast_2b")

    async def fake_slow_reason(session_id, turn_in, **kwargs):
        assert turn_in.reasoning_depth == "deep"
        assert len(turn_in.prefetched_cn_links) == 2
        return RouteDecision(
            route="cloud",
            emotion="happy",
            reply="补钙建议结合膳食奶制品、维生素D和适量负重运动，分次小剂量吸收更好。",
            card=CardPayload(title="科学补钙要点", points=["随餐补充维生素D", "每日适量日照与运动"], kind="summary"),
            cloud_reason="member_deep_reasoning",
            elapsed_ms=25,
            source="local_qwen4",
            reported_model="qwen4",
        )

    async def fake_synth(*args, **kwargs):
        return b"", 0

    monkeypatch.setattr("server.app.search_cn_knowledge_and_videos", fake_cn_search)
    monkeypatch.setattr(RUNTIME.router, "fast_decide", fake_fast_decide)
    monkeypatch.setattr(RUNTIME.router, "slow_reason", fake_slow_reason)
    monkeypatch.setattr(RUNTIME.tts, "synthesize", fake_synth)

    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()  # ready
        ws.send_json({"type": "hello", "member_id": "mom"})
        hello_ev = ws.receive_json()
        ws.send_json({"type": "unlock_member", "member_id": "mom",
                      "advanced_token": parent_headers()["X-Advanced-Token"]})
        assert ws.receive_json()["enabled"] is True
        assert hello_ev["ai_prefs"]["max_record_s"] == 75

        ws.send_json(
            {
                "type": "text_turn",
                "text": "请详细讲讲中老年人日常补钙、维生素D和饮食搭配应该注意哪些事项，顺便推荐几个国内能看的科普视频。",
            }
        )
        deep_msg = None
        while True:
            ev = ws.receive_json()
            if ev["type"] == "assistant_text" and ev.get("phase") == "deep":
                deep_msg = ev
            if ev["type"] == "turn_done":
                break

        assert deep_msg is not None
        assert deep_msg["card"] is not None
        links = deep_msg["card"]["links"]
        assert len(links) == 2
        assert links[0]["site"] == "B站"
        assert links[0]["url"].startswith("https://www.bilibili.com/video/")
        assert all("youtube" not in lk["url"] and "x.com" not in lk["url"] for lk in links)


def test_output_length_mode_overseas_child_safe_and_site_filters(tmp_path: Path):
    from server.router import _reply_max_chars_for_prefs

    assert _reply_max_chars_for_prefs("balanced", "quick") == 130
    assert _reply_max_chars_for_prefs("balanced", "200") == 220
    assert _reply_max_chars_for_prefs("fast", "400") == 430
    assert _reply_max_chars_for_prefs("deep", "auto") == 400

    store = HouseholdStore(tmp_path / "policy_prefs.db")
    child_p = store.get_member("child").effective_ai_prefs()
    assert child_p["child_safe_filter_enabled"] is True
    assert child_p["overseas_resources_enabled"] is False
    assert child_p["output_length_mode"] == "auto"

    updated = store.set_member_ai_prefs(
        "mom",
        {
            "output_length_mode": "400",
            "cn_resources_enabled": True,
            "overseas_resources_enabled": True,
            "child_safe_filter_enabled": False,
            "resource_sites": ["bilibili", "kepuchina", "youtube", "wikipedia"],
        },
    )
    assert updated is not None
    mp = updated.effective_ai_prefs()
    assert mp["output_length_mode"] == "400"
    assert mp["overseas_resources_enabled"] is True
    assert "youtube" in mp["resource_sites"]
    assert "zhihu" not in mp["resource_sites"]

    sample_links = [
        {"title": "B站儿童太空科普动画", "url": "https://www.bilibili.com/video/BV1kids123", "kind": "video"},
        {"title": "知乎成年人炒股攻略", "url": "https://www.zhihu.com/question/555", "kind": "article"},
        {"title": "YouTube Space Documentary", "url": "https://www.youtube.com/watch?v=abc123", "kind": "video"},
        {"title": "维基百科太阳系词条", "url": "https://zh.wikipedia.org/wiki/Solar_System", "kind": "article"},
        {"title": "科普中国：星星为什么会眨眼", "url": "https://www.kepuchina.cn/article/1", "kind": "article"},
    ]

    # 1) Default domestic-only: blocks YouTube & Wikipedia, respects unchecked zhihu
    cn_only = filter_card_links(
        sample_links,
        allow_cn=True,
        allow_overseas=False,
        child_safe_only=False,
        allowed_sites=["bilibili", "kepuchina"],
    )
    assert [x["site"] for x in cn_only] == ["B站", "科普中国"]

    # 2) Overseas enabled + selected sites: allows YouTube & Wikipedia and tags "需网络工具"
    with_overseas = filter_card_links(
        sample_links,
        allow_cn=True,
        allow_overseas=True,
        child_safe_only=False,
        allowed_sites=["bilibili", "kepuchina", "youtube", "wikipedia"],
    )
    urls = [x["url"] for x in with_overseas]
    assert "https://www.youtube.com/watch?v=abc123" in urls
    assert "https://zh.wikipedia.org/wiki/Solar_System" in urls
    assert "https://www.zhihu.com/question/555" not in urls
    yt = next(x for x in with_overseas if x["site"] == "YouTube")
    assert yt["region"] == "overseas"
    assert "需网络工具" in yt["meta"]

    # 3) Child-safe restriction ON: blocks YouTube, Zhihu, and adult/stock titles even if overseas ON
    child_safe = filter_card_links(
        sample_links + [
            {"title": "B站最新炒股暴富技巧", "url": "https://www.bilibili.com/video/BV1stock99", "kind": "video"},
        ],
        allow_cn=True,
        allow_overseas=True,
        child_safe_only=True,
        allowed_sites=["bilibili", "kepuchina", "youtube", "wikipedia", "zhihu"],
    )
    safe_urls = [x["url"] for x in child_safe]
    assert "https://www.bilibili.com/video/BV1kids123" in safe_urls
    assert "https://www.kepuchina.cn/article/1" in safe_urls
    assert "https://zh.wikipedia.org/wiki/Solar_System" in safe_urls
    assert "https://www.youtube.com/watch?v=abc123" not in safe_urls
    assert "https://www.zhihu.com/question/555" not in safe_urls
    assert "https://www.bilibili.com/video/BV1stock99" not in safe_urls


def test_truncated_json_recovery_turn_feedback_recall_and_cli_params(tmp_path: Path, monkeypatch):
    from server.router import build_codex_exec_command, build_cursor_cli_command, parse_fast_decision

    # 1) Truncated 2B JSON never leaks raw JSON keys to user/TTS
    broken = '{ "route": "local", "tier": "fast2b", "emotion": "happy", "reply": "好呀，我们开始数数吧！'
    dec = parse_fast_decision(broken, 120)
    assert dec.reply == "好呀，我们开始数数吧！"
    assert '"route"' not in dec.reply

    # 2) Codex & Cursor CLI parameter builders respect ephemeral/mode/effort
    cmd_codex_non_eph = build_codex_exec_command(
        tmp_path / "out.txt", model="gpt-6.3-astra", reasoning_effort="high", ephemeral=False
    )
    assert "--ephemeral" not in cmd_codex_non_eph
    assert 'model_reasoning_effort="high"' in cmd_codex_non_eph

    cmd_cursor_plan = build_cursor_cli_command("hi", model="claude-4.5-sonnet", mode="plan")
    assert "--mode" in cmd_cursor_plan and "plan" in cmd_cursor_plan

    # 3) Turn rating & recall/delete REST endpoints + CLI param controls persistence
    tmp_store = HouseholdStore(tmp_path / "turn_ops.db")
    monkeypatch.setattr(RUNTIME, "store", tmp_store)
    tid = tmp_store.record_turn(
        member_id="mom",
        session_id="s1",
        device_name="pad",
        user_text="维生素D什么时候吃？",
        assistant_text="建议随餐服用。",
        route="cloud:codex_exec",
    )
    client = TestClient(app, headers=parent_headers())

    r_rate = client.post(f"/api/household/turns/{tid}/feedback", json={"rating": -1, "note": "需要更详细"})
    assert r_rate.status_code == 200 and r_rate.json()["rating"] == -1
    turns = tmp_store.list_turns(member_id="mom", limit=5)
    assert turns[0]["feedback_rating"] == -1

    r_del = client.delete(f"/api/household/turns/{tid}")
    assert r_del.status_code == 200 and r_del.json()["deleted_turn_id"] == tid
    assert tmp_store.list_turns(member_id="mom", limit=5) == []

    # 4) WS set_controls persists Codex/Cursor CLI params
    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()  # ready
        ws.send_json(
            {
                "type": "set_controls",
                "codex_reasoning_effort": "high",
                "codex_timeout_s": 90,
                "codex_ephemeral": False,
                "cursor_cli_model": "claude-4.5-sonnet",
                "cursor_cli_mode": "plan",
                "cursor_cli_timeout_s": 45,
            }
        )
        ev = ws.receive_json()
        assert ev["type"] == "controls_updated"
        c = ev["controls"]
        assert c["codex_reasoning_effort"] == "high"
        assert c["codex_timeout_s"] == 90
        assert c["codex_ephemeral"] is False
        assert c["cursor_cli_model"] == "claude-4.5-sonnet"
        assert c["cursor_cli_mode"] == "plan"
        assert c["cursor_cli_timeout_s"] == 45


def test_bridge_precedes_prefetch_and_story_escalates_to_local_qwen4(tmp_path: Path, monkeypatch):
    """Ensure zero dead-silence before bridge voice, and story/joke turns route to local_qwen4."""
    from server.router import parse_fast_decision

    # 1) Tier alias normalization ("fast2b" -> "fast_2b")
    d_alias = parse_fast_decision('{"route":"local","tier":"fast2b","emotion":"happy","reply":"你好呀！"}', 50)
    assert d_alias.target_tier == "fast_2b"
    assert d_alias.route == "local"

    tmp_store = HouseholdStore(tmp_path / "bridge_order.db")
    monkeypatch.setattr(RUNTIME, "store", tmp_store)
    monkeypatch.setattr(RUNTIME.controls, "cloud_backend", "auto")
    client = TestClient(app, headers=parent_headers())

    # Enable web_search_enabled on child to verify story/joke still prefers local_qwen4 and skips scraping
    client.post(
        "/api/household/members/child/ai_prefs",
        json={"web_search_enabled": True, "recommend_links_enabled": True},
    )

    events_order: list[str] = []
    seen_backends: list[str] = []

    async def fake_cn_search(query, **kwargs):
        events_order.append("search_start")
        await asyncio.sleep(0.08)
        events_order.append("search_done")
        return {
            "ok": True,
            "keyword": query[:20],
            "videos": [],
            "articles": [],
            "links": [{"title": "百科科普", "url": "https://baike.baidu.com/item/1", "site": "百度百科", "kind": "article"}],
        }

    async def fake_fast_decide(turn_in):
        return RouteDecision(
            route="local",
            emotion="happy",
            reply="简单回答",
            card=None,
            cloud_reason="",
            elapsed_ms=10,
            source="mi50_fast",
            target_tier="fast_2b",
        )

    async def fake_slow_reason(session_id, turn_in, **kwargs):
        seen_backends.append(str(kwargs.get("backend") or ""))
        return RouteDecision(
            route="cloud",
            emotion="happy",
            reply="小树用本地深脑给你讲清楚啦！",
            card=None,
            cloud_reason="story_knowledge_escalate",
            elapsed_ms=20,
            source="local_qwen4",
            reported_model="qwen4",
        )

    async def fake_synth(text, *args, **kwargs):
        if "认真整理" in text:
            events_order.append("bridge_tts")
        return b"RIFF0000", 5

    monkeypatch.setattr("server.app.search_cn_knowledge_and_videos", fake_cn_search)
    monkeypatch.setattr(RUNTIME.router, "fast_decide", fake_fast_decide)
    monkeypatch.setattr(RUNTIME.router, "slow_reason", fake_slow_reason)
    monkeypatch.setattr(RUNTIME.tts, "synthesize", fake_synth)

    with client.websocket_connect("/ws/companion") as ws:
        ws.receive_json()  # ready
        # Short creative prompt -> escalates to local_qwen4, skips web scrape
        ws.send_json({"type": "text_turn", "text": "讲个冷笑话"})
        while True:
            if ws.receive_json()["type"] == "turn_done":
                break
        assert seen_backends[-1] == "local_qwen4"
        assert "search_start" not in events_order

        # Knowledge prompt with search -> bridge TTS runs BEFORE search completes
        events_order.clear()
        ws.send_json({"type": "text_turn", "text": "为什么天空是蓝色的，帮我查一下百科资料？"})
        while True:
            if ws.receive_json()["type"] == "turn_done":
                break
        assert seen_backends[-1] == "local_qwen4"
        assert "bridge_tts" in events_order and "search_done" in events_order
        assert events_order.index("bridge_tts") < events_order.index("search_done")



