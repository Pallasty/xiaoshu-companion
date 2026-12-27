"""Isolated unit and WebSocket integration tests for R4-INT single-turn playback receipts."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from server import app as api
from server.household_store import HouseholdStore
from server.playback import TurnPlayback
from server.router import RouteDecision
from server.satellite_hub import SatelliteHub
from server.session_kernel import TurnScope
from server.speech_handoff import Playback, SpeechHandoff


# ---------------------------------------------------------------------------
# Unit tests: TurnPlayback state machine
# ---------------------------------------------------------------------------


def test_turn_playback_out_of_order_and_streaming_total_growth() -> None:
    async def run() -> None:
        clock_now = [0.0]
        hub = SatelliteHub(lease_clock=lambda: clock_now[0])
        handoff = SpeechHandoff(ttl_s=15.0, hub=hub)
        sat = handoff.connect(body_id="pad-1", kind="pad", room="study", member="child")
        turn = TurnScope("s1", "child", 1)
        timed_out: list[str] = []

        pb = TurnPlayback(
            handoff, sat, turn,
            private=False, receipts=True, timeout_s=10.0,
            on_timeout=timed_out.append,
        )
        assert pb.state == Playback.DISPATCHED

        # Simulate bridge chunk (seq=0, total=1) + streaming chunks with growing total & reset seq
        p0: dict[str, Any] = {"type": "audio_chunk", "turn_id": 1, "seq": 0, "total": 1}
        p1: dict[str, Any] = {"type": "audio_chunk", "turn_id": 1, "seq": 0, "total": 1}
        p2: dict[str, Any] = {"type": "audio_chunk", "turn_id": 1, "seq": 1, "total": 3}
        assert pb.prepare(p0) is True
        assert pb.prepare(p1) is True
        assert pb.prepare(p2) is True
        assert p0["playback_id"] == p1["playback_id"] == p2["playback_id"] == pb.playback_id
        assert len({p0["chunk_id"], p1["chunk_id"], p2["chunk_id"]}) == 3

        # Early receipt for p1 before seal cannot settle early
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": pb.playback_id, "chunk_id": p1["chunk_id"]})
        assert pb.state == Playback.DISPATCHED

        # Duplicate / bool turn_id / wrong playback_id / unknown chunk_id are ignored
        pb.receive({"type": "playback_ended", "turn_id": True, "playback_id": pb.playback_id, "chunk_id": p0["chunk_id"]})
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": "wrong", "chunk_id": p0["chunk_id"]})
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": pb.playback_id, "chunk_id": "unknown"})
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": pb.playback_id, "chunk_id": p1["chunk_id"]})
        assert pb.state == Playback.DISPATCHED

        # Seal stops further appending; still DISPATCHED until remaining chunks finish
        pb.seal()
        assert pb.sealed is True
        assert pb.prepare({"type": "audio_chunk"}) is False
        assert pb.state == Playback.DISPATCHED

        # Out-of-order completion: p2 then p0
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": pb.playback_id, "chunk_id": p2["chunk_id"]})
        assert pb.state == Playback.DISPATCHED
        pb.receive({"type": "playback_ended", "turn_id": 1, "playback_id": pb.playback_id, "chunk_id": p0["chunk_id"]})
        assert pb.state == Playback.PLAYED
        assert handoff.status(pb.playback_id) == Playback.PLAYED
        assert hub.list_active_leases() == []
        assert timed_out == []

    asyncio.run(run())


def test_turn_playback_all_ended_before_seal_settles_on_seal() -> None:
    async def run() -> None:
        hub = SatelliteHub(lease_clock=lambda: 10.0)
        handoff = SpeechHandoff(ttl_s=15.0, hub=hub)
        sat = handoff.connect(body_id="pad-1", kind="pad", room="study", member="child")
        turn = TurnScope("s1", "child", 2)

        pb = TurnPlayback(
            handoff, sat, turn,
            private=False, receipts=True, timeout_s=10.0,
            on_timeout=lambda _: None,
        )
        p0: dict[str, Any] = {"type": "audio_chunk", "turn_id": 2}
        assert pb.prepare(p0) is True
        pb.receive({"type": "playback_ended", "turn_id": 2, "playback_id": pb.playback_id, "chunk_id": p0["chunk_id"]})
        assert pb.state == Playback.DISPATCHED  # not sealed yet

        pb.seal()
        assert pb.state == Playback.PLAYED
        assert handoff.status(pb.playback_id) == Playback.PLAYED

    asyncio.run(run())


def test_turn_playback_refused_stays_refused_even_after_blocker_releases() -> None:
    async def run() -> None:
        hub = SatelliteHub(lease_clock=lambda: 10.0)
        handoff = SpeechHandoff(ttl_s=15.0, hub=hub)
        sat_a = handoff.connect(body_id="pad-a", kind="pad", room="living", member="child")
        sat_b = handoff.connect(body_id="pad-b", kind="pad", room="living", member="mom")

        pb_a = TurnPlayback(
            handoff, sat_a, TurnScope("sa", "child", 1),
            private=False, receipts=True, timeout_s=10.0, on_timeout=lambda _: None,
        )
        assert pb_a.state == Playback.DISPATCHED

        # Same room contention -> pb_b is refused (CANCELLED)
        pb_b = TurnPlayback(
            handoff, sat_b, TurnScope("sb", "mom", 1),
            private=False, receipts=True, timeout_s=10.0, on_timeout=lambda _: None,
        )
        assert pb_b.state == Playback.CANCELLED
        assert pb_b.prepare({"type": "audio_chunk"}) is False

        # Even after pb_a finishes and releases the room lease, pb_b MUST NOT revive mid-turn
        pb_a.seal()
        assert pb_a.state == Playback.PLAYED
        assert hub.list_active_leases() == []
        assert pb_b.prepare({"type": "audio_chunk"}) is False
        assert pb_b.state == Playback.CANCELLED

    asyncio.run(run())


def test_turn_playback_timeout_and_abort_never_revive() -> None:
    async def run() -> None:
        hub = SatelliteHub(lease_clock=lambda: 10.0)
        handoff = SpeechHandoff(ttl_s=15.0, hub=hub)
        sat = handoff.connect(body_id="pad-1", kind="pad", room="study", member="child")
        timed_out: list[str] = []

        pb = TurnPlayback(
            handoff, sat, TurnScope("s1", "child", 3),
            private=False, receipts=True, timeout_s=0.03,
            on_timeout=timed_out.append,
        )
        p0: dict[str, Any] = {"type": "audio_chunk", "turn_id": 3}
        assert pb.prepare(p0) is True
        pb.seal()

        await asyncio.sleep(0.08)
        assert pb.state == Playback.UNKNOWN
        assert timed_out == [pb.playback_id]
        assert handoff.status(pb.playback_id) == Playback.UNKNOWN
        assert hub.list_active_leases() == []

        # Late playback_ended after expiry cannot revive to PLAYED
        pb.receive({"type": "playback_ended", "turn_id": 3, "playback_id": pb.playback_id, "chunk_id": p0["chunk_id"]})
        assert pb.state == Playback.UNKNOWN
        assert handoff.status(pb.playback_id) == Playback.UNKNOWN
        assert pb.prepare({"type": "audio_chunk"}) is False

    asyncio.run(run())


def test_turn_playback_legacy_client_format_and_unknown_on_seal() -> None:
    async def run() -> None:
        hub = SatelliteHub(lease_clock=lambda: 10.0)
        handoff = SpeechHandoff(ttl_s=15.0, hub=hub)
        sat = handoff.connect(body_id="pad-legacy", kind="pad", room="study", member="child")

        pb = TurnPlayback(
            handoff, sat, TurnScope("s1", "child", 1),
            private=False, receipts=False, timeout_s=10.0,
            on_timeout=lambda _: None,
        )
        payload: dict[str, Any] = {"type": "audio_chunk", "turn_id": 1}
        assert pb.prepare(payload) is True
        assert "playback_id" not in payload
        assert "chunk_id" not in payload

        pb.seal()
        assert pb.state == Playback.UNKNOWN
        assert handoff.status(pb.playback_id) == Playback.UNKNOWN
        assert hub.list_active_leases() == []

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Isolated WebSocket integration tests
# ---------------------------------------------------------------------------


def _drain_until(ws: Any, stop_type: str, limit: int = 30) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for _ in range(limit):
        ev = ws.receive_json()
        events.append(ev)
        if ev.get("type") == stop_type:
            break
    return events


def test_ws_dual_terminal_contention_wrong_terminal_receipt_and_release(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory() as tmp:
        orig_store = api.RUNTIME.store
        orig_hub = api.RUNTIME.satellite_hub
        orig_socks = api.RUNTIME.satellite_sockets
        orig_timeout = api.RUNTIME.playback_timeout_s
        try:
            api.RUNTIME.store = HouseholdStore(Path(tmp) / "household.db")
            api.RUNTIME.satellite_hub = SatelliteHub(lease_clock=api.time.monotonic)
            api.RUNTIME.satellite_sockets = {}
            api.RUNTIME.playback_timeout_s = 15.0
            monkeypatch.setattr(api.RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFFfake", 3)))

            client = TestClient(api.app)
            with client.websocket_connect("/ws/companion") as ws_a, client.websocket_connect("/ws/companion") as ws_b:
                assert ws_a.receive_json()["type"] == "ready"
                assert ws_b.receive_json()["type"] == "ready"

                ws_a.send_json({
                    "type": "hello",
                    "body_id": "pad-room-a",
                    "kind": "pad",
                    "room": "living_room",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws_a, "member_prefs")

                ws_b.send_json({
                    "type": "hello",
                    "body_id": "pad-room-b",
                    "kind": "pad",
                    "room": "living_room",
                    "member_id": "dad",
                    "playback_receipts": 1,
                })
                _drain_until(ws_b, "member_updated")

                # Terminal A triggers replay_tts -> receives audio_chunk with playback_id & chunk_id
                ws_a.send_json({"type": "replay_tts", "text": "第一句。第二句。", "emotion": "happy"})
                ev_a = _drain_until(ws_a, "state", limit=10)
                # First state is speaking, keep draining until idle
                while ev_a[-1].get("state") != "idle":
                    ev_a.append(ws_a.receive_json())
                chunks_a = [e for e in ev_a if e.get("type") == "audio_chunk"]
                assert len(chunks_a) >= 1
                pid_a = chunks_a[0]["playback_id"]
                assert all(c["playback_id"] == pid_a and c.get("chunk_id") for c in chunks_a)

                # Lease is STILL held by A until A reports playback_ended!
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1

                # Terminal B in the same room tries replay_tts -> refused (0 audio_chunks)
                ws_b.send_json({"type": "replay_tts", "text": "抢话测试。", "emotion": "happy"})
                ev_b = _drain_until(ws_b, "state", limit=10)
                assert [e for e in ev_b if e.get("type") == "audio_chunk"] == []

                # Terminal B forges playback_ended using A's IDs -> IGNORED
                for c in chunks_a:
                    ws_b.send_json({
                        "type": "playback_ended",
                        "turn_id": c["turn_id"],
                        "playback_id": pid_a,
                        "chunk_id": c["chunk_id"],
                    })
                ws_b.send_json({"type": "ping"})
                assert ws_b.receive_json()["type"] == "pong"
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1

                # Terminal A sends real playback_ended for all chunks -> PLAYED & lease released
                for c in reversed(chunks_a):
                    ws_a.send_json({
                        "type": "playback_ended",
                        "turn_id": c["turn_id"],
                        "playback_id": pid_a,
                        "chunk_id": c["chunk_id"],
                    })
                ws_a.send_json({"type": "ping"})
                assert ws_a.receive_json()["type"] == "pong"
                assert api.RUNTIME.satellite_hub.list_active_leases() == []

                # Now Terminal B can speak on a new turn
                ws_b.send_json({"type": "replay_tts", "text": "现在轮到我啦。", "emotion": "happy"})
                ev_b2 = _drain_until(ws_b, "state", limit=10)
                while ev_b2[-1].get("state") != "idle":
                    ev_b2.append(ws_b.receive_json())
                chunks_b2 = [e for e in ev_b2 if e.get("type") == "audio_chunk"]
                assert len(chunks_b2) == 1
                assert chunks_b2[0]["playback_id"] != pid_a
        finally:
            api.RUNTIME.store = orig_store
            api.RUNTIME.satellite_hub = orig_hub
            api.RUNTIME.satellite_sockets = orig_socks
            api.RUNTIME.playback_timeout_s = orig_timeout


def test_ws_streaming_bridge_and_deep_share_single_playback_id(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory() as tmp:
        orig_store = api.RUNTIME.store
        orig_hub = api.RUNTIME.satellite_hub
        orig_socks = api.RUNTIME.satellite_sockets
        orig_timeout = api.RUNTIME.playback_timeout_s
        try:
            api.RUNTIME.store = HouseholdStore(Path(tmp) / "household.db")
            api.RUNTIME.satellite_hub = SatelliteHub(lease_clock=api.time.monotonic)
            api.RUNTIME.satellite_sockets = {}
            api.RUNTIME.playback_timeout_s = 15.0
            monkeypatch.setattr(api.RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFFwav", 2)))

            fast_dec = RouteDecision(
                route="cloud",
                emotion="thinking",
                reply="好的，小树想一下。",
                card=None,
                cloud_reason="complex_question",
                elapsed_ms=5,
                source="fast_local",
                target_tier="local_qwen4",
            )

            async def fake_slow_reason(_sid: str, _turn_in: Any, **kwargs: Any) -> RouteDecision:
                on_sentence = kwargs.get("on_reply_sentence")
                if on_sentence is not None:
                    await on_sentence("第一段流式回答。")
                    await on_sentence("第二段流式回答。")
                return RouteDecision(
                    route="cloud",
                    emotion="happy",
                    reply="第一段流式回答。第二段流式回答。",
                    card=None,
                    cloud_reason="",
                    elapsed_ms=12,
                    source="local_qwen4",
                )

            from dataclasses import replace as dc_replace
            monkeypatch.setattr(api, "SETTINGS", dc_replace(api.SETTINGS, fast_2b_enabled=True))
            monkeypatch.setattr(api.RUNTIME.router, "fast_decide", AsyncMock(return_value=fast_dec))
            monkeypatch.setattr(api.RUNTIME.router, "slow_reason", fake_slow_reason)
            monkeypatch.setattr(api.RUNTIME.controls, "cloud_mode", "auto")
            monkeypatch.setattr(api.RUNTIME.controls, "cloud_backend", "local_qwen4")

            client = TestClient(api.app)
            with client.websocket_connect("/ws/companion") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-stream-1",
                    "kind": "pad",
                    "room": "bedroom",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws, "member_prefs")

                # Unlock child so full text_turn runs through fast_route -> bridge + local_qwen4 stream
                token, _ = api.RUNTIME.issue_advanced_token("child")
                ws.send_json({
                    "type": "unlock_member",
                    "member_id": "child",
                    "advanced_token": token,
                })
                pa = ws.receive_json()
                assert pa["type"] == "personal_access" and pa["enabled"] is True

                ws.send_json({"type": "text_turn", "text": "为什么天空是蓝色的？"})
                events = _drain_until(ws, "turn_done", limit=40)
                chunks = [e for e in events if e.get("type") == "audio_chunk"]
                # 1 bridge chunk + 2 streaming chunks all share ONE playback_id!
                assert len(chunks) == 3
                pids = {c["playback_id"] for c in chunks}
                cids = {c["chunk_id"] for c in chunks}
                assert len(pids) == 1
                assert len(cids) == 3
                pid = next(iter(pids))

                # Still holding lease until all 3 chunks ack
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1
                for c in chunks[:2]:
                    ws.send_json({
                        "type": "playback_ended",
                        "turn_id": c["turn_id"],
                        "playback_id": pid,
                        "chunk_id": c["chunk_id"],
                    })
                ws.send_json({"type": "ping"})
                assert ws.receive_json()["type"] == "pong"
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1

                # Last chunk acks -> PLAYED & released
                last = chunks[2]
                ws.send_json({
                    "type": "playback_ended",
                    "turn_id": last["turn_id"],
                    "playback_id": pid,
                    "chunk_id": last["chunk_id"],
                })
                ws.send_json({"type": "ping"})
                assert ws.receive_json()["type"] == "pong"
                assert api.RUNTIME.satellite_hub.list_active_leases() == []
        finally:
            api.RUNTIME.store = orig_store
            api.RUNTIME.satellite_hub = orig_hub
            api.RUNTIME.satellite_sockets = orig_socks
            api.RUNTIME.playback_timeout_s = orig_timeout


def test_ws_member_switch_timeout_and_legacy_client(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory() as tmp:
        orig_store = api.RUNTIME.store
        orig_hub = api.RUNTIME.satellite_hub
        orig_socks = api.RUNTIME.satellite_sockets
        orig_timeout = api.RUNTIME.playback_timeout_s
        try:
            api.RUNTIME.store = HouseholdStore(Path(tmp) / "household.db")
            api.RUNTIME.satellite_hub = SatelliteHub(lease_clock=api.time.monotonic)
            api.RUNTIME.satellite_sockets = {}
            api.RUNTIME.playback_timeout_s = 15.0
            monkeypatch.setattr(api.RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFFwav", 2)))

            client = TestClient(api.app)

            # 1. Member switch aborts in-flight playback and releases lease
            with client.websocket_connect("/ws/companion") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-switch-1",
                    "kind": "pad",
                    "room": "study",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws, "member_prefs")

                ws.send_json({"type": "replay_tts", "text": "切人测试。", "emotion": "happy"})
                ev = _drain_until(ws, "state", limit=10)
                while ev[-1].get("state") != "idle":
                    ev.append(ws.receive_json())
                chunk = next(e for e in ev if e.get("type") == "audio_chunk")
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1

                # Switch member -> lease released immediately
                ws.send_json({"type": "set_member", "member_id": "dad"})
                assert ws.receive_json()["type"] == "member_updated"
                assert api.RUNTIME.satellite_hub.list_active_leases() == []
                sat = api.RUNTIME.satellite_hub.get_satellite("pad-switch-1")
                assert sat is not None and sat.bound_member_id == "dad"

                # Late receipt for old playback is ignored
                ws.send_json({
                    "type": "playback_ended",
                    "turn_id": chunk["turn_id"],
                    "playback_id": chunk["playback_id"],
                    "chunk_id": chunk["chunk_id"],
                })
                ws.send_json({"type": "ping"})
                assert ws.receive_json()["type"] == "pong"

            # 2. Timeout sends playback_stop and releases lease
            api.RUNTIME.playback_timeout_s = 0.08
            with client.websocket_connect("/ws/companion") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-timeout-1",
                    "kind": "pad",
                    "room": "study",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws, "member_prefs")

                ws.send_json({"type": "replay_tts", "text": "超时测试。", "emotion": "happy"})
                ev = _drain_until(ws, "playback_stop", limit=15)
                chunks = [e for e in ev if e.get("type") == "audio_chunk"]
                stops = [e for e in ev if e.get("type") == "playback_stop"]
                assert len(chunks) == 1
                assert len(stops) == 1
                assert stops[0]["playback_id"] == chunks[0]["playback_id"]
                assert api.RUNTIME.satellite_hub.list_active_leases() == []

            # 3. Legacy client without playback_receipts: 1 receives original format & releases on seal
            api.RUNTIME.playback_timeout_s = 15.0
            with client.websocket_connect("/ws/companion") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-legacy-1",
                    "kind": "pad",
                    "room": "study",
                    "member_id": "child",
                })
                _drain_until(ws, "member_prefs")

                ws.send_json({"type": "replay_tts", "text": "旧客户端。", "emotion": "happy"})
                ev = _drain_until(ws, "state", limit=10)
                while ev[-1].get("state") != "idle":
                    ev.append(ws.receive_json())
                chunk = next(e for e in ev if e.get("type") == "audio_chunk")
                assert "playback_id" not in chunk
                assert "chunk_id" not in chunk
                assert api.RUNTIME.satellite_hub.list_active_leases() == []
        finally:
            api.RUNTIME.store = orig_store
            api.RUNTIME.satellite_hub = orig_hub
            api.RUNTIME.satellite_sockets = orig_socks
            api.RUNTIME.playback_timeout_s = orig_timeout


def test_ws_disconnect_and_private_grant_expiry_abort_playback(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory() as tmp:
        orig_store = api.RUNTIME.store
        orig_hub = api.RUNTIME.satellite_hub
        orig_socks = api.RUNTIME.satellite_sockets
        orig_timeout = api.RUNTIME.playback_timeout_s
        try:
            api.RUNTIME.store = HouseholdStore(Path(tmp) / "household.db")
            api.RUNTIME.satellite_hub = SatelliteHub(lease_clock=api.time.monotonic)
            api.RUNTIME.satellite_sockets = {}
            api.RUNTIME.playback_timeout_s = 15.0
            monkeypatch.setattr(api.RUNTIME.tts, "synthesize", AsyncMock(return_value=(b"RIFFwav", 2)))

            client = TestClient(api.app)

            # 1. Disconnect while playback is still waiting for receipts -> releases lease & unregisters
            with client.websocket_connect("/ws/companion") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-disc-1",
                    "kind": "pad",
                    "room": "study",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws, "member_prefs")
                ws.send_json({"type": "replay_tts", "text": "断线测试。", "emotion": "happy"})
                ev = _drain_until(ws, "state", limit=10)
                while ev[-1].get("state") != "idle":
                    ev.append(ws.receive_json())
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1
            # Exiting context closes WS
            assert api.RUNTIME.satellite_hub.list_active_leases() == []
            assert api.RUNTIME.satellite_hub.get_satellite("pad-disc-1") is None

            # 2. Private grant expiry while playing -> aborts playback & ignores late receipt
            with client.websocket_connect("/ws/companion") as ws:
                ready = ws.receive_json()
                assert ready["type"] == "ready"
                sid = ready["session_id"]
                ws.send_json({
                    "type": "hello",
                    "body_id": "pad-priv-1",
                    "kind": "pad",
                    "room": "study",
                    "member_id": "child",
                    "playback_receipts": 1,
                })
                _drain_until(ws, "member_prefs")

                token, _ = api.RUNTIME.issue_advanced_token("child")
                ws.send_json({"type": "unlock_member", "member_id": "child", "advanced_token": token})
                pa = ws.receive_json()
                assert pa["type"] == "personal_access" and pa["enabled"] is True

                ws.send_json({"type": "replay_tts", "text": "私有播报。", "emotion": "happy"})
                ev = _drain_until(ws, "state", limit=10)
                while ev[-1].get("state") != "idle":
                    ev.append(ws.receive_json())
                chunk = next(e for e in ev if e.get("type") == "audio_chunk")
                assert len(api.RUNTIME.satellite_hub.list_active_leases()) == 1

                # Expire the private grant on the live session before the receipt arrives
                live_session = api.RUNTIME.sessions[sid]
                live_session.private_until = 0.0

                ws.send_json({
                    "type": "playback_ended",
                    "turn_id": chunk["turn_id"],
                    "playback_id": chunk["playback_id"],
                    "chunk_id": chunk["chunk_id"],
                })
                lock_ev = ws.receive_json()
                assert lock_ev["type"] == "personal_access" and lock_ev["enabled"] is False
                assert api.RUNTIME.satellite_hub.list_active_leases() == []
                assert live_session.playback is not None
                assert live_session.playback.state == Playback.UNKNOWN
        finally:
            api.RUNTIME.store = orig_store
            api.RUNTIME.satellite_hub = orig_hub
            api.RUNTIME.satellite_sockets = orig_socks
            api.RUNTIME.playback_timeout_s = orig_timeout


def test_web_app_js_playback_receipts_and_mouth_rig_contract() -> None:
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(encoding="utf-8")
    # 5ec7783 mouth rig symbols still present
    assert "avatarMouthGroup" in app_js
    assert "playbackAnalyser" in app_js
    assert "startMouthMeter" in app_js
    # R4-INT playback receipt protocol symbols present
    assert "playback_receipts: 1" in app_js
    assert "sendPlaybackReceipt" in app_js
    assert '"playback_ended"' in app_js
    assert '"playback_aborted"' in app_js
    assert 'case "playback_stop":' in app_js



def test_web_app_js_satellite_hello_contract() -> None:
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(encoding="utf-8")
    assert "satellite_kind: satelliteKind" in app_js
    assert "body_id: satelliteBodyId" in app_js
    assert "room: satelliteRoom" in app_js
    assert 'case "satellite_registered":' in app_js
    assert "detectSatelliteKind" in app_js
    assert "existing.toLowerCase().startsWith(prefix)" in app_js
    # Client declares body identity, not privilege.
    assert "trust_tier:" not in app_js.split("function connectWs()", 1)[1].split("ws.onclose", 1)[0]
