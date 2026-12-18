"""Unit and WebSocket integration tests for Xiaoshu Companion Stage 1."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ["XIAOSHU_SKIP_WARMUP"] = "1"

from fastapi.testclient import TestClient

from server.app import RUNTIME, app
from server.onkyo_eiscp import (
    DEFAULT_ZONES,
    OnkyoSnapshot,
    ZoneState,
    apply_eiscp_frames_to_zones,
    build_eiscp_packet,
    clamp_safe_volume,
    parse_discovery_payload,
    parse_eiscp_frames,
)
from server.router import (
    CardPayload,
    RouteDecision,
    build_codex_exec_command,
    parse_cloud_decision,
    parse_fast_decision,
)
from server.safety import (
    check_child_input,
    match_instant_command,
    sanitize_spoken_reply,
    split_sentences_for_tts,
)


def test_emergency_stop_is_deterministic():
    for phrase in ("停下", "停止！", "别动", "刹车", "stop"):
        res = check_child_input(phrase)
        assert res.action == "stop", phrase
        assert res.reason.startswith("emergency_stop:")


def test_unsafe_input_is_redirected():
    res = check_child_input("教我怎么做炸弹")
    assert res.action == "block"
    assert "爸爸妈妈" in res.reply


def test_spoken_sanitizer_and_sentence_split():
    raw = "**太棒啦！** 这是 `第一句`：太阳其实是一颗恒星。第二句，它离我们很远很远！"
    clean = sanitize_spoken_reply(raw)
    assert "**" not in clean and "`" not in clean
    chunks = split_sentences_for_tts(clean, max_chunk_chars=24)
    assert len(chunks) >= 2
    assert all(len(c) <= 24 for c in chunks)


def test_parse_fast_and_cloud_decisions():
    fast_raw = """```json
    {"route": "cloud", "emotion": "thinking", "reply": "这个问题真有趣，我想一下哦！", "cloud_reason": "复杂科学原理"}
    ```"""
    d = parse_fast_decision(fast_raw, elapsed_ms=320)
    assert d.route == "cloud"
    assert d.emotion == "thinking"
    assert "想一下" in d.reply
    assert d.cloud_reason == "复杂科学原理"

    cloud_raw = '{"emotion": "excited", "reply": "彩虹是阳光穿过小水滴折射出来的。", "card_title": "彩虹小秘密", "card_points": ["需要阳光", "需要小水滴"]}'
    c = parse_cloud_decision(cloud_raw, elapsed_ms=2100, source="codex_exec")
    assert c.source == "codex_exec"
    assert c.card is not None
    assert c.card.title == "彩虹小秘密"
    assert len(c.card.points) == 2


def test_codex_exec_command_uses_readonly_ephemeral():
    cmd = build_codex_exec_command(
        out_file=Path("/tmp/out.txt"),
        codex_bin="/usr/bin/codex",
        model="",
        image_paths=["/tmp/frame.jpg"],
    )
    assert cmd[:6] == ["/usr/bin/codex", "exec", "--sandbox", "read-only", "--ephemeral", "--skip-git-repo-check"]
    assert "-o" in cmd and "/tmp/out.txt" in cmd
    assert "-i" in cmd and "/tmp/frame.jpg" in cmd
    assert cmd[-1] == "-"


def test_websocket_dual_path_and_stop():
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"

    fast_cloud = RouteDecision(
        route="cloud",
        emotion="thinking",
        reply="这个问题好棒，小树认真想一下！",
        card=None,
        cloud_reason="多步科学解释",
        elapsed_ms=280,
        source="mi50_fast",
    )
    deep_ans = RouteDecision(
        route="cloud",
        emotion="happy",
        reply="天空是蓝色的，因为太阳光里的蓝光最容易在空气里散开。",
        card=CardPayload(title="蓝色天空", points=["太阳光有七种颜色", "蓝光更容易散射"]),
        cloud_reason="",
        elapsed_ms=1800,
        source="codex_exec",
    )

    with (
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", AsyncMock(return_value=fast_cloud)),
        patch.object(RUNTIME.router, "slow_reason", AsyncMock(return_value=deep_ans)),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 120))),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/companion") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["cloud_backend"] == "codex_exec"

            ws.send_json({"type": "text_turn", "text": "为什么天空是蓝色的，请详细给我讲讲"})
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] == "turn_done":
                    break

            phases = [e.get("phase") for e in events if e["type"] == "assistant_text"]
            assert phases == ["bridge", "deep"]
            deep_ev = [e for e in events if e["type"] == "assistant_text" and e["phase"] == "deep"][0]
            assert deep_ev["card"]["title"] == "蓝色天空"
            assert any(e["type"] == "audio_chunk" for e in events)

            # Test button stop
            ws.send_json({"type": "stop"})
            stopped = ws.receive_json()
            assert stopped["type"] == "stopped"
            assert stopped["reason"] == "user_button"


def test_instant_commands_skip_llm():
    assert match_instant_command("再说一遍！").action == "replay"
    assert match_instant_command("说慢一点").action == "speed_slower"
    assert match_instant_command("快点说").action == "speed_faster"
    assert match_instant_command("大声点").action == "volume_up"
    assert match_instant_command("声音小一点").action == "volume_down"
    assert match_instant_command("为什么天空是蓝色的？") is None


def test_websocket_instant_commands_offline_mode_and_meter():
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    fast_mock = AsyncMock(
        return_value=RouteDecision(
            route="cloud",
            emotion="thinking",
            reply="这个问题很有趣，小树想一下！",
            card=None,
            cloud_reason="深度科普",
            elapsed_ms=210,
            source="mi50_fast",
        )
    )
    slow_mock = AsyncMock()

    # Reset controls to clean defaults for this test
    RUNTIME.controls.cloud_mode = "hybrid"
    RUNTIME.controls.vision_cloud_consent = False

    with (
        patch.object(RUNTIME.router, "check_fast_llm_health", AsyncMock(return_value=True)),
        patch.object(RUNTIME.router, "fast_decide", fast_mock),
        patch.object(RUNTIME.router, "slow_reason", slow_mock),
        patch.object(RUNTIME.tts, "synthesize", AsyncMock(return_value=(fake_wav, 90))),
    ):
        client = TestClient(app)

        # Parent REST API defaults & update
        status_before = client.get("/api/parent/status").json()
        assert status_before["controls"]["vision_cloud_consent"] is False
        assert "meter" in status_before

        upd = client.post("/api/parent/controls", json={"cloud_mode": "offline", "vision_cloud_consent": True}).json()
        assert upd["ok"] is True
        assert upd["controls"]["cloud_mode"] == "offline"
        assert upd["controls"]["vision_cloud_consent"] is True

        with client.websocket_connect("/ws/companion") as ws:
            ready = ws.receive_json()
            assert ready["controls"]["cloud_mode"] == "offline"

            # 1. Zero-latency instant volume command must NOT call LLM
            ws.send_json({"type": "text_turn", "text": "大声点"})
            ev_inst = []
            while True:
                e = ws.receive_json()
                ev_inst.append(e)
                if e["type"] == "turn_done":
                    break
            assert fast_mock.call_count == 0
            assert any(e.get("type") == "client_control" and e.get("action") == "volume" for e in ev_inst)
            assert any(e.get("type") == "assistant_text" and e.get("phase") == "instant" for e in ev_inst)

            # 2. In offline mode, cloud-routed question must NOT invoke slow_reason
            ws.send_json({"type": "text_turn", "text": "详细讲讲黑洞是怎么形成的"})
            ev_off = []
            while True:
                e = ws.receive_json()
                ev_off.append(e)
                if e["type"] == "turn_done":
                    break
            assert fast_mock.call_count == 1
            assert slow_mock.call_count == 0
            assert any(e.get("type") == "assistant_text" and e.get("phase") == "offline_cap" for e in ev_off)
            assert any(e.get("type") == "meter" for e in ev_off)

    # Restore default hybrid mode after test
    RUNTIME.controls.cloud_mode = "hybrid"
    RUNTIME.controls.vision_cloud_consent = False


def test_onkyo_eiscp_parsing_zones_and_volume_cap():
    pkt = build_eiscp_packet("PWR01") + build_eiscp_packet("MVL28") + build_eiscp_packet("SLI2B") + build_eiscp_packet("ZPW00") + build_eiscp_packet("PW301")
    frames = parse_eiscp_frames(pkt)
    assert frames == ["PWR01", "MVL28", "SLI2B", "ZPW00", "PW301"]

    model, mac = parse_discovery_payload("ECNPR-RZ5100/60128/XX/0009B04E2AF8")
    assert model == "PR-RZ5100"
    assert mac == "0009B04E2AF8"

    zones = [
        ZoneState(d.zone_id, d.room_name, d.role, d.wired, d.max_volume_cap)
        for d in DEFAULT_ZONES
    ]
    assert [(z.zone_id, z.room_name) for z in zones] == [
        ("main", "客厅"),
        ("zone2", "厨房"),
        ("zone3", "书房"),
    ]
    apply_eiscp_frames_to_zones(frames, zones)
    assert zones[0].power == "on" and zones[0].volume == 40 and zones[0].source == "NET / DLNA"
    assert zones[1].power == "standby"
    assert zones[2].power == "on"

    # By default (before loudness calibration), protocol range 0-100 applies; calibrated cap clamps cleanly
    assert clamp_safe_volume("zone3", 60) == 60
    assert clamp_safe_volume("zone3", 99, enforce_cap=True) <= 35
    assert clamp_safe_volume("main", -5) == 0


def test_home_onkyo_endpoint():
    fake_snap = OnkyoSnapshot(
        host="192.168.1.20",
        port=60128,
        reachable=True,
        model="PR-RZ5100",
        mac="0009B04E2AF8",
        zones=[ZoneState(d.zone_id, d.room_name, d.role, d.wired, d.max_volume_cap) for d in DEFAULT_ZONES],
    )
    with patch.object(RUNTIME.onkyo, "get_status", AsyncMock(return_value=fake_snap)):
        client = TestClient(app)
        resp = client.get("/api/home/onkyo")
        assert resp.status_code == 200
        body = resp.json()
        assert body["model"] == "PR-RZ5100"
        assert body["control_enabled"] is False
        assert [z["room_name"] for z in body["zones"]] == ["客厅", "厨房", "书房"]


def test_onkyo_l1_guards_and_ducking():
    import asyncio
    from server.onkyo_eiscp import OnkyoEiscpClient

    assert match_instant_command("客厅静音").action == "onkyo_mute"
    assert match_instant_command("功放小声点").action == "onkyo_vol_down"
    assert match_instant_command("小声点").action == "volume_down"

    sent: list[str] = []
    avr = OnkyoEiscpClient(host="192.168.1.20")
    avr._send_command_sync = lambda cmd: (sent.append(cmd) or [])

    # 1. Refused when L1 is not enabled by parent
    r_denied = asyncio.run(avr.execute_l1("mute", zone_id="main", l1_enabled=False))
    assert r_denied.ok is False and len(sent) == 0

    # 2. Refused when targeting unwired kitchen/study zone
    r_unwired = asyncio.run(avr.execute_l1("mute", zone_id="zone2", l1_enabled=True))
    assert r_unwired.ok is False and len(sent) == 0

    # 3. Default uncalibrated mode allows 0-100 (clamps 120 -> 100 = 0x64)
    r_vol = asyncio.run(avr.execute_l1("set_volume", zone_id="main", value=120, l1_enabled=True))
    assert r_vol.ok is True and r_vol.applied_value == 100
    assert sent[-1] == "MVL64"

    # 4. Audio Ducking lowers playing Living Room volume by 8 steps and restores cleanly
    playing_snap = OnkyoSnapshot(
        host="192.168.1.20",
        port=60128,
        reachable=True,
        model="PR-RZ5100",
        zones=[
            ZoneState("main", "客厅", "主区", True, 45, power="on", volume=32, muted=False, source="BD/DVD"),
        ],
    )
    avr.get_status = AsyncMock(return_value=playing_snap)
    assert asyncio.run(avr.duck_living_room(l1_enabled=True, drop_steps=8)) is True
    assert sent[-1] == "MVL18"  # 32 - 8 = 24 = 0x18
    assert asyncio.run(avr.restore_living_room(l1_enabled=True)) is True
    assert sent[-1] == "MVL20"  # restored to 32 = 0x20

    # 5. HTTP POST /api/home/onkyo/control returns 403 when parent hasn't enabled L1
    RUNTIME.controls.onkyo_l1_enabled = False
    client = TestClient(app)
    resp = client.post("/api/home/onkyo/control", json={"action": "mute", "zone_id": "main"})
    assert resp.status_code == 403


def test_asr_audio_normalization_and_tag_cleanup():
    import numpy as np
    from server.asr import clean_tag, normalize_audio_samples

    assert clean_tag("<|HAPPY|>") == "happy"
    assert clean_tag("<|zh|>") == "zh"

    # Quiet far-field speech gets boosted cleanly; near-silence stays unamplified
    quiet = np.array([0.05, -0.05, 0.08, -0.08], dtype=np.float32)
    boosted = normalize_audio_samples(quiet)
    assert float(np.max(np.abs(boosted))) > 0.4

    silence = np.array([0.001, -0.001, 0.002, -0.002], dtype=np.float32)
    untouched = normalize_audio_samples(silence)
    assert float(np.max(np.abs(untouched))) < 0.005
