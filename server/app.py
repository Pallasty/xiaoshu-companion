"""FastAPI + WebSocket real-time server for Xiaoshu Companion (Stage 1)."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .ab_bridge import AgentBridgeAdapter
from .asr import LocalAsrEngine
from .config import SETTINGS
from .router import CardPayload, CognitiveRouter, RouteDecision, TurnInput
from .safety import check_child_input, split_sentences_for_tts
from .tts import AVAILABLE_VOICES, LocalMandarinTtsEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("xiaoshu.app")


@dataclass
class SessionRecord:
    session_id: str
    device_name: str = "mobile-node"
    voice: str = SETTINGS.tts_voice
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    turn_seq: int = 0
    state: str = "idle"
    history: list[dict[str, str]] = field(default_factory=list)
    active_task: asyncio.Task[None] | None = None


class CompanionRuntime:
    """Holds shared Stage 1 engines and parent-visible telemetry."""

    def __init__(self) -> None:
        self.asr = LocalAsrEngine()
        self.tts = LocalMandarinTtsEngine()
        self.router = CognitiveRouter()
        self.ab = AgentBridgeAdapter()
        self.sessions: dict[str, SessionRecord] = {}
        self.recent_turns: deque[dict[str, Any]] = deque(maxlen=30)
        self.stats = {
            "total_turns": 0,
            "local_routes": 0,
            "cloud_routes": 0,
            "safety_stops": 0,
            "safety_blocks": 0,
        }
        self.started_at = time.time()

    async def warmup(self) -> None:
        logger.info("Warming up local ASR and Kokoro Mandarin TTS...")
        await asyncio.gather(self.asr.warmup(), self.tts.warmup())
        ab_status = await self.ab.get_status()
        fast_ok = await self.router.check_fast_llm_health()
        logger.info(
            "Stage 1 runtime ready (fast_llm=%s, ab=%s, cloud=%s)",
            fast_ok,
            ab_status.reachable,
            SETTINGS.cloud_backend,
        )


RUNTIME = CompanionRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if SETTINGS.web_dir.exists():
        logger.info("Serving mobile PWA from %s", SETTINGS.web_dir)
    # Optional eager warmup (skip in unit tests via env var).
    import os

    if os.environ.get("XIAOSHU_SKIP_WARMUP", "0") != "1":
        asyncio.create_task(RUNTIME.warmup())
    yield


app = FastAPI(title="Xiaoshu Companion Stage 1", lifespan=lifespan)

if SETTINGS.web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(SETTINGS.web_dir)), name="static")


def _card_to_dict(card: CardPayload | None) -> dict[str, Any] | None:
    if card is None:
        return None
    return {"title": card.title, "points": card.points, "kind": card.kind}


@app.get("/")
async def serve_index():
    return FileResponse(SETTINGS.web_dir / "index.html")


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse(SETTINGS.web_dir / "manifest.json", media_type="application/manifest+json")


@app.get("/healthz")
async def healthz():
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    ab = await RUNTIME.ab.get_status()
    return JSONResponse(
        {
            "ok": True,
            "fast_llm_ok": fast_ok,
            "cloud_backend": SETTINGS.cloud_backend,
            "ab_connected": ab.reachable,
            "resident_name": ab.resident_name,
            "active_sessions": len(RUNTIME.sessions),
        }
    )


@app.get("/api/parent/status")
async def parent_status():
    """Read-only parent dashboard data: session states, route counts, and recent text summaries."""
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    ab = await RUNTIME.ab.get_status()
    return JSONResponse(
        {
            "uptime_s": int(time.time() - RUNTIME.started_at),
            "fast_llm_ok": fast_ok,
            "cloud_backend": SETTINGS.cloud_backend,
            "ab_status": {
                "reachable": ab.reachable,
                "resident_name": ab.resident_name,
                "node_id": ab.node_id,
            },
            "stats": RUNTIME.stats,
            "active_sessions": [
                {
                    "session_id": s.session_id,
                    "device_name": s.device_name,
                    "state": s.state,
                    "voice": s.voice,
                    "turns": s.turn_seq,
                    "last_active_s_ago": int(time.time() - s.last_active_at),
                }
                for s in RUNTIME.sessions.values()
            ],
            "recent_turns": list(RUNTIME.recent_turns),
        }
    )


async def _send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    await ws.send_json(payload)


async def _stream_tts_reply(
    ws: WebSocket,
    session: SessionRecord,
    turn_id: int,
    text: str,
    emotion: str,
) -> None:
    chunks = split_sentences_for_tts(text)
    if not chunks:
        return
    session.state = "speaking"
    await _send_json(ws, {"type": "state", "state": "speaking", "emotion": emotion, "turn_id": turn_id})

    for idx, chunk in enumerate(chunks):
        if session.turn_seq != turn_id:
            return
        try:
            wav_bytes, tts_ms = await RUNTIME.tts.synthesize(chunk, voice=session.voice)
        except Exception as exc:
            logger.warning("TTS synthesis failed for chunk %r: %s", chunk, exc)
            continue
        if session.turn_seq != turn_id:
            return
        await _send_json(
            ws,
            {
                "type": "audio_chunk",
                "turn_id": turn_id,
                "seq": idx,
                "total": len(chunks),
                "text": chunk,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "elapsed_ms": tts_ms,
            },
        )


async def _handle_turn(
    ws: WebSocket,
    session: SessionRecord,
    turn_id: int,
    *,
    raw_text: str | None = None,
    audio_bytes: bytes | None = None,
    mime_type: str = "audio/wav",
) -> None:
    t_turn_start = time.perf_counter()
    asr_ms = 0
    child_text = (raw_text or "").strip()

    try:
        if audio_bytes is not None:
            session.state = "thinking"
            await _send_json(ws, {"type": "state", "state": "thinking", "emotion": "curious", "turn_id": turn_id})
            tr = await RUNTIME.asr.transcribe(audio_bytes, mime_type=mime_type)
            if session.turn_seq != turn_id:
                return
            asr_ms = tr.elapsed_ms
            child_text = tr.text.strip()
            await _send_json(
                ws,
                {
                    "type": "transcript",
                    "text": child_text,
                    "duration_s": tr.duration_s,
                    "elapsed_ms": asr_ms,
                    "turn_id": turn_id,
                },
            )

        if not child_text:
            session.state = "idle"
            await _send_json(ws, {"type": "state", "state": "idle", "emotion": "curious", "turn_id": turn_id})
            await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})
            return

        RUNTIME.stats["total_turns"] += 1

        # 1. Deterministic child safety & emergency stop gate.
        safety = check_child_input(child_text)
        if safety.action == "stop":
            RUNTIME.stats["safety_stops"] += 1
            await RUNTIME.router.cancel_session_slow_path(session.session_id)
            session.state = "stopped"
            await _send_json(
                ws,
                {
                    "type": "assistant_text",
                    "text": safety.reply,
                    "route": "local",
                    "phase": "safety",
                    "emotion": "gentle",
                    "card": None,
                    "elapsed_ms": 0,
                    "turn_id": turn_id,
                },
            )
            await _send_json(ws, {"type": "stopped", "reason": safety.reason, "turn_id": turn_id})
            return

        if safety.action == "block":
            RUNTIME.stats["safety_blocks"] += 1
            await _send_json(
                ws,
                {
                    "type": "assistant_text",
                    "text": safety.reply,
                    "route": "local",
                    "phase": "safety",
                    "emotion": "gentle",
                    "card": {"title": "安全小提醒", "points": ["危险的事情不尝试", "有疑问先问爸爸妈妈"], "kind": "safety"},
                    "elapsed_ms": 0,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, safety.reply, "gentle")
            session.state = "idle"
            await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})
            return

        # 2. Local MI50 fast path decision.
        session.state = "thinking"
        await _send_json(ws, {"type": "state", "state": "thinking", "emotion": "curious", "turn_id": turn_id})
        turn_in = TurnInput(text=child_text, history=list(session.history))
        fast_decision: RouteDecision = await RUNTIME.router.fast_decide(turn_in)
        if session.turn_seq != turn_id:
            return

        if fast_decision.route == "local":
            RUNTIME.stats["local_routes"] += 1
            await _send_json(
                ws,
                {
                    "type": "assistant_text",
                    "text": fast_decision.reply,
                    "route": "local",
                    "phase": "direct",
                    "emotion": fast_decision.emotion,
                    "card": _card_to_dict(fast_decision.card),
                    "elapsed_ms": fast_decision.elapsed_ms,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, fast_decision.reply, fast_decision.emotion)
            if session.turn_seq != turn_id:
                return
            _append_history(session, child_text, fast_decision.reply)
            _record_turn_summary(session, child_text, fast_decision.reply, "local", asr_ms, fast_decision.elapsed_ms, t_turn_start)
            session.state = "idle"
            await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})
            return

        # 3. Cloud slow path: immediately speak bridge phrase while codex exec runs in parallel!
        RUNTIME.stats["cloud_routes"] += 1
        slow_task = asyncio.create_task(
            RUNTIME.router.slow_reason(session.session_id, turn_in, reason=fast_decision.cloud_reason)
        )
        try:
            await _send_json(
                ws,
                {
                    "type": "assistant_text",
                    "text": fast_decision.reply,
                    "route": "cloud",
                    "phase": "bridge",
                    "emotion": "thinking",
                    "card": None,
                    "elapsed_ms": fast_decision.elapsed_ms,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, fast_decision.reply, "thinking")
            if session.turn_seq != turn_id:
                slow_task.cancel()
                return

            session.state = "thinking"
            await _send_json(ws, {"type": "state", "state": "thinking", "emotion": "thinking", "turn_id": turn_id})
            deep_decision = await slow_task
            if session.turn_seq != turn_id:
                return

            await _send_json(
                ws,
                {
                    "type": "assistant_text",
                    "text": deep_decision.reply,
                    "route": "cloud",
                    "phase": "deep",
                    "emotion": deep_decision.emotion,
                    "card": _card_to_dict(deep_decision.card),
                    "elapsed_ms": deep_decision.elapsed_ms,
                    "turn_id": turn_id,
                },
            )
            await _stream_tts_reply(ws, session, turn_id, deep_decision.reply, deep_decision.emotion)
            if session.turn_seq != turn_id:
                return
            _append_history(session, child_text, deep_decision.reply)
            _record_turn_summary(
                session,
                child_text,
                deep_decision.reply,
                f"cloud:{deep_decision.source}",
                asr_ms,
                deep_decision.elapsed_ms,
                t_turn_start,
            )
            session.state = "idle"
            await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})
        finally:
            if not slow_task.done():
                slow_task.cancel()

    except asyncio.CancelledError:
        await RUNTIME.router.cancel_session_slow_path(session.session_id)
        raise
    except Exception as exc:
        logger.exception("Turn %d failed: %s", turn_id, exc)
        if session.turn_seq == turn_id:
            session.state = "idle"
            await _send_json(ws, {"type": "error", "message": "小树刚才走神了一下，我们再试一次吧！"})
            await _send_json(ws, {"type": "turn_done", "turn_id": turn_id})


def _append_history(session: SessionRecord, user_text: str, assistant_text: str) -> None:
    session.history.append({"role": "user", "content": user_text})
    session.history.append({"role": "assistant", "content": assistant_text})
    if len(session.history) > 12:
        session.history = session.history[-12:]


def _record_turn_summary(
    session: SessionRecord,
    user_text: str,
    reply_text: str,
    route: str,
    asr_ms: int,
    llm_ms: int,
    t_start: float,
) -> None:
    RUNTIME.recent_turns.append(
        {
            "ts": int(time.time()),
            "session_id": session.session_id,
            "device": session.device_name,
            "route": route,
            "asr_ms": asr_ms,
            "llm_ms": llm_ms,
            "total_ms": int((time.perf_counter() - t_start) * 1000),
            "child_preview": user_text[:60],
            "reply_preview": reply_text[:80],
        }
    )


async def _cancel_active_turn(session: SessionRecord) -> None:
    session.turn_seq += 1
    if session.active_task is not None and not session.active_task.done():
        session.active_task.cancel()
        try:
            await session.active_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
    session.active_task = None
    await RUNTIME.router.cancel_session_slow_path(session.session_id)


@app.websocket("/ws/companion")
async def companion_ws(ws: WebSocket):
    await ws.accept()
    session_id = uuid.uuid4().hex[:10]
    session = SessionRecord(session_id=session_id)
    RUNTIME.sessions[session_id] = session

    ab = await RUNTIME.ab.get_status()
    fast_ok = await RUNTIME.router.check_fast_llm_health()
    await _send_json(
        ws,
        {
            "type": "ready",
            "session_id": session_id,
            "resident_name": ab.resident_name,
            "ab_connected": ab.reachable,
            "fast_llm_ok": fast_ok,
            "cloud_backend": SETTINGS.cloud_backend,
            "voice": session.voice,
            "voices": list(AVAILABLE_VOICES),
        },
    )

    try:
        while True:
            msg = await ws.receive_json()
            session.last_active_at = time.time()
            mtype = str(msg.get("type") or "")

            if mtype == "hello":
                name = str(msg.get("device_name") or "").strip()[:40]
                if name:
                    session.device_name = name

            elif mtype == "set_voice":
                voice = str(msg.get("voice") or "")
                if voice in AVAILABLE_VOICES:
                    session.voice = voice
                    await _send_json(ws, {"type": "voice_updated", "voice": voice})

            elif mtype == "interrupt":
                await _cancel_active_turn(session)
                session.state = "listening"
                await _send_json(
                    ws,
                    {"type": "state", "state": "listening", "emotion": "curious", "turn_id": session.turn_seq},
                )

            elif mtype == "stop":
                await _cancel_active_turn(session)
                session.state = "stopped"
                await _send_json(ws, {"type": "stopped", "reason": "user_button", "turn_id": session.turn_seq})

            elif mtype == "text_turn":
                text = str(msg.get("text") or "").strip()
                if not text:
                    continue
                await _cancel_active_turn(session)
                tid = session.turn_seq
                session.active_task = asyncio.create_task(
                    _handle_turn(ws, session, tid, raw_text=text)
                )

            elif mtype == "audio_turn":
                b64 = str(msg.get("audio_b64") or "")
                mime = str(msg.get("mime_type") or "audio/wav")
                if not b64:
                    continue
                try:
                    audio_bytes = base64.b64decode(b64)
                except Exception:
                    await _send_json(ws, {"type": "error", "message": "音频格式有误，请再说一次。"})
                    continue
                await _cancel_active_turn(session)
                tid = session.turn_seq
                session.active_task = asyncio.create_task(
                    _handle_turn(ws, session, tid, audio_bytes=audio_bytes, mime_type=mime)
                )

            elif mtype == "ping":
                await _send_json(ws, {"type": "pong", "ts": time.time()})

    except WebSocketDisconnect:
        logger.info("Session %s (%s) disconnected", session_id, session.device_name)
    finally:
        await _cancel_active_turn(session)
        RUNTIME.sessions.pop(session_id, None)
