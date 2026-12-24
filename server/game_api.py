"""Standard Game Companion API v1 (`/api/v1/companion/*`).

Provides a clean, sandboxed, engine-agnostic HTTP + SSE interface so any HTML5/Canvas,
Godot, Unity, or Python mini-game can embed Xiaoshu as an AI playmate:
- Strict sandbox isolation: game turns NEVER invoke home-control, desktop CLI, or parent settings.
- Full multimodal pipeline reuse: Rust native WAV decode + SenseVoice ASR, CPU vision lenses
  (`bare`/`ocr`/`diff_zoom`/`crop_zoom`/`doc_deskew`), local Qwen4 streaming, and local TTS.
- Built-in event commentary engine with cooldown throttling so rapid game events never spam speech.
- Per-(member, game_id) persistent cross-run memory (`game_memories` table).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Body, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .avatars import get_avatar
from .config import SETTINGS
from .game_context import GameContext, normalize_game_context
from .router import RouteDecision, TurnInput
from .rust_media import RUST_MEDIA
from .vision import VisionFrame, parse_ws_images

logger = logging.getLogger("xiaoshu.game_api")

API_VERSION = "1.0.0"
SESSION_TTL_S = 3600 * 4
MAX_ACTIVE_SESSIONS = 64
DEFAULT_EVENT_COOLDOWN_S = 6.0
HIGH_PRIORITY_COOLDOWN_S = 2.0
_GAME_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_MEM_KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$")

_HIGH_PRIORITY_EVENTS = frozenset(
    {
        "level_clear",
        "victory",
        "boss_defeat",
        "achievement",
        "stuck_help",
        "game_over",
    }
)
_AUTO_MEMORY_EVENTS = frozenset({"level_clear", "victory", "boss_defeat", "achievement"})


@dataclass
class GameCompanionSession:
    session_id: str
    token: str
    game_id: str
    game_name: str
    member_id: str
    member_name: str
    member_role: str
    avatar_id: str
    voice: str
    tts_speed: float
    created_at: float
    last_active_at: float
    event_cooldown_s: float = DEFAULT_EVENT_COOLDOWN_S
    last_spoken_event_at: float = 0.0
    game_context: GameContext | None = None
    recent_events: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)

    def append_history(self, user_text: str, bot_reply: str) -> None:
        if user_text:
            self.history.append({"role": "user", "content": user_text[:280]})
        if bot_reply:
            self.history.append({"role": "assistant", "content": bot_reply[:360]})
        if len(self.history) > 12:
            self.history = self.history[-12:]

    def record_event_summary(self, line: str) -> None:
        cleaned = " ".join(str(line or "").split()).strip()[:96]
        if not cleaned:
            return
        self.recent_events.append(cleaned)
        if len(self.recent_events) > 6:
            self.recent_events = self.recent_events[-6:]

    def merged_game_context(self, incoming: GameContext | None = None) -> GameContext:
        base = incoming or self.game_context or GameContext(game_id=self.game_id, game_name=self.game_name)
        recent = base.recent_summary
        if not recent and self.recent_events:
            recent = "；".join(self.recent_events[-3:])[:160]
        return GameContext(
            game_id=self.game_id,
            game_name=base.game_name or self.game_name or self.game_id,
            game_version=base.game_version,
            scene=base.scene,
            spirit=base.spirit,
            mode=base.mode,
            recent_summary=recent,
        )


class GameSessionRegistry:
    """In-memory bounded registry of active sandboxed game companion sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, GameCompanionSession] = {}

    def prune_expired(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s.last_active_at > SESSION_TTL_S]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) >= MAX_ACTIVE_SESSIONS:
            oldest_sid = min(self._sessions, key=lambda k: self._sessions[k].last_active_at)
            self._sessions.pop(oldest_sid, None)

    def create(
        self,
        *,
        game_id: str,
        game_name: str,
        member_id: str,
        member_name: str,
        member_role: str,
        avatar_id: str,
        voice: str,
        tts_speed: float,
        event_cooldown_s: float = DEFAULT_EVENT_COOLDOWN_S,
        game_context: GameContext | None = None,
    ) -> GameCompanionSession:
        self.prune_expired()
        now = time.time()
        sid = f"gs_{secrets.token_hex(8)}"
        token = f"xsc_{secrets.token_urlsafe(24)}"
        rec = GameCompanionSession(
            session_id=sid,
            token=token,
            game_id=game_id,
            game_name=game_name or game_id,
            member_id=member_id,
            member_name=member_name,
            member_role=member_role,
            avatar_id=avatar_id,
            voice=voice,
            tts_speed=tts_speed,
            created_at=now,
            last_active_at=now,
            event_cooldown_s=max(1.0, min(60.0, float(event_cooldown_s))),
            game_context=game_context,
        )
        self._sessions[sid] = rec
        return rec

    def get_verified(self, session_id: str, token: str) -> tuple[GameCompanionSession | None, str]:
        self.prune_expired()
        sid = str(session_id or "").strip()
        rec = self._sessions.get(sid)
        if rec is None:
            return None, "会话不存在或已过期"
        if not token or not secrets.compare_digest(rec.token, token):
            return None, "会话令牌校验失败"
        rec.last_active_at = time.time()
        return rec, ""

    def delete(self, session_id: str, token: str) -> tuple[bool, str]:
        rec, err = self.get_verified(session_id, token)
        if rec is None:
            return False, err
        self._sessions.pop(rec.session_id, None)
        return True, ""

    def active_count(self) -> int:
        self.prune_expired()
        return len(self._sessions)


def _extract_token(
    payload: dict[str, Any],
    x_companion_token: str | None,
    authorization: str | None,
) -> str:
    if x_companion_token and x_companion_token.strip():
        return x_companion_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return str(payload.get("session_token") or "").strip()


def _validate_game_id(raw: Any) -> str:
    gid = str(raw or "").strip().lower()
    if not gid or not _GAME_ID_RE.fullmatch(gid):
        return ""
    return gid


def _parse_api_frames(raw_frames: Any) -> list[VisionFrame]:
    """Normalize client frames (accepts `{b64, mime_type}` or data-URL strings) via `parse_ws_images`."""
    if not isinstance(raw_frames, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_frames[:2]:
        if isinstance(item, str) and item.strip():
            s = item.strip()
            mime = "image/jpeg"
            b64 = s
            if s.startswith("data:") and ";base64," in s:
                hdr, b64 = s.split(";base64,", 1)
                mime = hdr[5:].strip() or "image/jpeg"
            normalized.append({"b64": b64, "mime_type": mime, "tag": "game_canvas"})
        elif isinstance(item, dict):
            b64 = str(item.get("b64") or item.get("data") or "").strip()
            mime = str(item.get("mime_type") or item.get("mime") or "image/jpeg").strip()
            if b64.startswith("data:") and ";base64," in b64:
                hdr, b64 = b64.split(";base64,", 1)
                mime = hdr[5:].strip() or mime
            normalized.append({"b64": b64, "mime_type": mime, "tag": str(item.get("tag") or "game_canvas")})
    return parse_ws_images(normalized)


def build_game_companion_router(runtime: Any) -> tuple[APIRouter, GameSessionRegistry]:
    """Create the `/api/v1/companion` APIRouter bound to the active CompanionRuntime."""
    router = APIRouter(prefix="/api/v1/companion", tags=["game-companion-v1"])
    registry = GameSessionRegistry()

    def _resolve_session_or_ephemeral(
        payload: dict[str, Any],
        token: str,
    ) -> tuple[GameCompanionSession | None, bool, JSONResponse | None]:
        sid = str(payload.get("session_id") or "").strip()
        if sid:
            sess, err = registry.get_verified(sid, token)
            if sess is None:
                status = 404 if "不存在" in err else 401
                return None, False, JSONResponse({"ok": False, "error": err}, status_code=status)
            return sess, False, None

        # Stateless quick-call mode for lightweight scripts: requires a valid game_id.
        gid = _validate_game_id(payload.get("game_id") or (payload.get("game_context") or {}).get("game_id"))
        if not gid:
            return (
                None,
                False,
                JSONResponse({"ok": False, "error": "需要提供有效的 session_id 或 game_id"}, status_code=400),
            )
        member = runtime.store.resolve_member(str(payload.get("member_id") or "").strip() or None)
        gname = str(payload.get("game_name") or (payload.get("game_context") or {}).get("game_name") or gid)[:32]
        ephemeral = GameCompanionSession(
            session_id="ephemeral",
            token="",
            game_id=gid,
            game_name=gname,
            member_id=member.member_id,
            member_name=member.display_name,
            member_role=member.role,
            avatar_id=member.avatar_id or "xiaoshu",
            voice=member.tts_voice or SETTINGS.tts_voice,
            tts_speed=float(SETTINGS.tts_speed),
            created_at=time.time(),
            last_active_at=time.time(),
        )
        return ephemeral, True, None

    def _build_sandboxed_turn_input(
        sess: GameCompanionSession,
        *,
        user_text: str,
        frames: list[VisionFrame],
        game_context: GameContext,
        output_length_mode: str = "short",
    ) -> TurnInput:
        active_av = get_avatar(sess.avatar_id)
        game_mems = runtime.store.list_game_memories(member_id=sess.member_id, game_id=sess.game_id, limit=6)
        mem_snippets = [f"[{m['category']}] {m['mem_key']}: {m['content']}" for m in game_mems]
        member_obj = runtime.store.get_member(sess.member_id)
        member_ai_prefs = member_obj.effective_ai_prefs() if member_obj is not None else {}
        return TurnInput(
            text=user_text,
            history=list(sess.history),
            vision_frames=frames,
            # Hard sandbox invariants: never leak frames to cloud, never run host/home tools.
            allow_cloud_vision=False,
            member_id=sess.member_id,
            member_name=sess.member_name,
            member_role=sess.member_role,
            avatar_id=sess.avatar_id,
            avatar_name=active_av.name if active_av else "小树",
            avatar_persona=active_av.persona_hint if active_av else "",
            memory_snippets=mem_snippets,
            allow_external_lookup=False,
            max_lookup_steps=0,
            onkyo_l1_enabled=False,
            onkyo_volume_cap_enabled=True,
            game_context=game_context,
            reasoning_depth="fast",
            output_length_mode=output_length_mode,
            tone_style=str(member_ai_prefs.get("tone_style") or ""),
            custom_tone_note=str(member_ai_prefs.get("custom_tone_note") or ""),
            web_search_enabled=False,
            recommend_links_enabled=False,
            cn_resources_enabled=False,
            overseas_resources_enabled=False,
            child_safe_filter_enabled=(sess.member_role == "child"),
            vision_lens_stats=runtime.store.list_vision_lens_stats() if frames else [],
        )

    async def _synthesize_optional_audio(
        text: str,
        sess: GameCompanionSession,
        *,
        want_audio: bool,
        voice_override: str = "",
        speed_override: float | None = None,
    ) -> tuple[str, str, int]:
        if not want_audio or not text.strip():
            return "", "", 0
        try:
            wav_bytes, tts_ms = await runtime.tts.synthesize(
                text,
                voice=voice_override or sess.voice,
                speed=float(speed_override) if speed_override is not None else sess.tts_speed,
            )
            return base64.b64encode(wav_bytes).decode("ascii"), "local_tts", int(tts_ms)
        except Exception as exc:
            logger.warning("Game API TTS synthesis skipped: %s", exc)
            return "", "", 0

    @router.get("/health")
    async def companion_api_health():
        return JSONResponse(
            {
                "ok": True,
                "api_version": API_VERSION,
                "active_sessions": registry.active_count(),
                "capabilities": {
                    "sessions": True,
                    "turn_json": True,
                    "turn_sse_stream": True,
                    "voice_wav_input": True,
                    "canvas_vision_lenses": True,
                    "event_commentary_cooldown": True,
                    "game_memory": True,
                    "sandbox_no_home_tools": True,
                },
                "native_accel": RUST_MEDIA.status_dict(),
                "sdk_url": "/sdk/xiaoshu-game-sdk.js",
                "demo_url": "/sdk/demo.html",
            }
        )

    @router.post("/sessions")
    async def create_game_session(payload: dict[str, Any] = Body(...)):
        gid = _validate_game_id(payload.get("game_id"))
        if not gid:
            return JSONResponse(
                {"ok": False, "error": "game_id 必须为 1-32 位小写字母/数字/短横线/下划线"},
                status_code=400,
            )
        member = runtime.store.resolve_member(str(payload.get("member_id") or "").strip() or None)
        gname = str(payload.get("game_name") or gid).strip()[:32] or gid
        try:
            cooldown_s = float(payload.get("event_cooldown_s", DEFAULT_EVENT_COOLDOWN_S))
        except (TypeError, ValueError):
            cooldown_s = DEFAULT_EVENT_COOLDOWN_S
        raw_ctx = payload.get("game_context")
        if isinstance(raw_ctx, dict) and not raw_ctx.get("game_id"):
            raw_ctx = {**raw_ctx, "game_id": gid, "game_name": gname}
        ctx = normalize_game_context(raw_ctx) or GameContext(game_id=gid, game_name=gname)

        sess = registry.create(
            game_id=gid,
            game_name=gname,
            member_id=member.member_id,
            member_name=member.display_name,
            member_role=member.role,
            avatar_id=str(payload.get("avatar_id") or member.avatar_id or "xiaoshu"),
            voice=str(payload.get("voice") or member.tts_voice or SETTINGS.tts_voice),
            tts_speed=float(payload.get("tts_speed") or SETTINGS.tts_speed),
            event_cooldown_s=cooldown_s,
            game_context=ctx,
        )
        return JSONResponse(
            {
                "ok": True,
                "session_id": sess.session_id,
                "session_token": sess.token,
                "game_id": sess.game_id,
                "game_name": sess.game_name,
                "member_id": sess.member_id,
                "member_name": sess.member_name,
                "member_role": sess.member_role,
                "avatar_id": sess.avatar_id,
                "event_cooldown_s": sess.event_cooldown_s,
                "expires_in_s": SESSION_TTL_S,
                "sandbox": {
                    "home_control_allowed": False,
                    "desktop_cli_allowed": False,
                    "cloud_vision_allowed": False,
                    "memory_scope": f"family:member:{sess.member_id}:game:{sess.game_id}",
                },
            }
        )

    @router.delete("/sessions/{session_id}")
    async def close_game_session(
        session_id: str,
        x_companion_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ):
        token = _extract_token({}, x_companion_token, authorization)
        ok, err = registry.delete(session_id, token)
        if not ok:
            status = 404 if "不存在" in err else 401
            return JSONResponse({"ok": False, "error": err}, status_code=status)
        return JSONResponse({"ok": True, "session_id": session_id})

    @router.post("/turn")
    async def game_companion_turn(
        payload: dict[str, Any] = Body(...),
        x_companion_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ):
        t0 = time.perf_counter()
        token = _extract_token(payload, x_companion_token, authorization)
        sess, is_ephemeral, err_resp = _resolve_session_or_ephemeral(payload, token)
        if err_resp is not None or sess is None:
            return err_resp

        user_text = str(payload.get("text") or "").strip()
        asr_ms = 0
        audio_b64 = str(payload.get("audio_wav_b64") or "").strip()
        if not user_text and audio_b64:
            try:
                raw_audio = base64.b64decode(audio_b64)
                mime = str(payload.get("audio_mime_type") or "audio/wav")
                tr = await runtime.asr.transcribe(raw_audio, mime_type=mime)
                user_text = (tr.text or "").strip()
                asr_ms = int(tr.elapsed_ms)
            except Exception as exc:
                return JSONResponse({"ok": False, "error": f"语音识别失败：{exc}"}, status_code=400)

        frames = _parse_api_frames(payload.get("frames"))
        if not user_text and not frames:
            return JSONResponse({"ok": False, "error": "至少需要提供 text、audio_wav_b64 或 frames"}, status_code=400)
        if not user_text and frames:
            user_text = "请看看我现在的游戏画面，用简洁有趣的话给我一个小提示！"

        raw_ctx = payload.get("game_context")
        if isinstance(raw_ctx, dict) and not raw_ctx.get("game_id"):
            raw_ctx = {**raw_ctx, "game_id": sess.game_id, "game_name": sess.game_name}
        incoming_ctx = normalize_game_context(raw_ctx)
        if incoming_ctx is not None:
            sess.game_context = incoming_ctx
        eff_ctx = sess.merged_game_context(incoming_ctx)

        want_audio = bool(payload.get("want_audio", True))
        want_stream = bool(payload.get("stream", False))
        voice_override = str(payload.get("voice") or "").strip()
        speed_override = payload.get("tts_speed")
        output_len = str(payload.get("output_length_mode") or "short").strip()
        if output_len not in ("short", "auto", "detailed"):
            output_len = "short"

        turn_in = _build_sandboxed_turn_input(
            sess,
            user_text=user_text,
            frames=frames,
            game_context=eff_ctx,
            output_length_mode=output_len,
        )

        if want_stream:
            async def _sse_gen() -> AsyncIterator[str]:
                q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

                async def _on_sentence(sent: str) -> None:
                    await q.put(("delta", {"text": sent}))
                    if want_audio:
                        b64_wav, eng, t_ms = await _synthesize_optional_audio(
                            sent,
                            sess,
                            want_audio=True,
                            voice_override=voice_override,
                            speed_override=speed_override,
                        )
                        if b64_wav:
                            await q.put(("audio", {"text": sent, "audio_wav_b64": b64_wav, "tts_engine": eng, "tts_ms": t_ms}))

                async def _run() -> None:
                    try:
                        dec = await runtime.router.slow_reason(
                            f"game:{sess.session_id}",
                            turn_in,
                            reason=f"game_turn:{sess.game_id}",
                            backend="local_qwen4",
                            allow_cloud_fallback=False,
                            tool_executor=None,
                            on_reply_sentence=_on_sentence,
                        )
                        if not is_ephemeral:
                            sess.append_history(user_text, dec.reply)
                        elapsed = int((time.perf_counter() - t0) * 1000)
                        await q.put(
                            (
                                "done",
                                {
                                    "ok": True,
                                    "session_id": sess.session_id,
                                    "game_id": sess.game_id,
                                    "user_text": user_text,
                                    "reply": dec.reply,
                                    "emotion": dec.emotion,
                                    "vision_lens_badge": dec.vision_lens_badge,
                                    "asr_ms": asr_ms,
                                    "elapsed_ms": elapsed,
                                },
                            )
                        )
                    except Exception as exc:
                        await q.put(("error", {"ok": False, "error": str(exc)}))
                    finally:
                        await q.put(None)

                yield f"event: meta\ndata: {json.dumps({'session_id': sess.session_id, 'game_id': sess.game_id, 'user_text': user_text}, ensure_ascii=False)}\n\n"
                runner = asyncio.create_task(_run())
                try:
                    while True:
                        item = await q.get()
                        if item is None:
                            break
                        ev_name, ev_data = item
                        yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                finally:
                    if not runner.done():
                        runner.cancel()

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

        decision: RouteDecision = await runtime.router.slow_reason(
            f"game:{sess.session_id}",
            turn_in,
            reason=f"game_turn:{sess.game_id}",
            backend="local_qwen4",
            allow_cloud_fallback=False,
            tool_executor=None,
        )
        if not is_ephemeral:
            sess.append_history(user_text, decision.reply)

        audio_wav_b64, tts_engine, tts_ms = await _synthesize_optional_audio(
            decision.reply,
            sess,
            want_audio=want_audio,
            voice_override=voice_override,
            speed_override=speed_override,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return JSONResponse(
            {
                "ok": True,
                "session_id": sess.session_id,
                "game_id": sess.game_id,
                "user_text": user_text,
                "reply": decision.reply,
                "emotion": decision.emotion,
                "vision_scene": decision.vision_scene,
                "vision_lens_badge": decision.vision_lens_badge,
                "audio_wav_b64": audio_wav_b64,
                "tts_engine": tts_engine,
                "tts_ms": tts_ms,
                "asr_ms": asr_ms,
                "elapsed_ms": elapsed_ms,
            }
        )

    @router.post("/event")
    async def game_companion_event(
        payload: dict[str, Any] = Body(...),
        x_companion_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ):
        t0 = time.perf_counter()
        token = _extract_token(payload, x_companion_token, authorization)
        sess, is_ephemeral, err_resp = _resolve_session_or_ephemeral(payload, token)
        if err_resp is not None or sess is None:
            return err_resp

        event_type = str(payload.get("event_type") or "custom").strip().lower()[:40] or "custom"
        summary = " ".join(str(payload.get("summary") or "").split()).strip()[:180]
        if not summary:
            summary = f"触发游戏事件 {event_type}"
        priority = str(payload.get("priority") or ("high" if event_type in _HIGH_PRIORITY_EVENTS else "normal")).strip().lower()
        force_speak = bool(payload.get("force_speak", False))
        want_audio = bool(payload.get("want_audio", True))

        raw_ctx = payload.get("game_context")
        if isinstance(raw_ctx, dict) and not raw_ctx.get("game_id"):
            raw_ctx = {**raw_ctx, "game_id": sess.game_id, "game_name": sess.game_name}
        incoming_ctx = normalize_game_context(raw_ctx)
        if incoming_ctx is not None:
            sess.game_context = incoming_ctx
        sess.record_event_summary(f"[{event_type}] {summary}")

        # Auto-persist milestone achievements to cross-run game memory.
        saved_mem = None
        if event_type in _AUTO_MEMORY_EVENTS:
            mem_key = f"milestone_{event_type}_{int(time.time()) % 100000}"
            try:
                saved_mem = runtime.store.save_game_memory(
                    member_id=sess.member_id,
                    game_id=sess.game_id,
                    mem_key=mem_key,
                    category="achievement",
                    content=summary,
                )
            except Exception as exc:
                logger.debug("Auto game memory save skipped: %s", exc)

        # Cooldown anti-spam throttle
        now = time.time()
        min_gap = (
            min(sess.event_cooldown_s, HIGH_PRIORITY_COOLDOWN_S)
            if priority in ("high", "critical")
            else sess.event_cooldown_s
        )
        elapsed_since_last = now - sess.last_spoken_event_at
        if not force_speak and sess.last_spoken_event_at > 0 and elapsed_since_last < min_gap:
            return JSONResponse(
                {
                    "ok": True,
                    "session_id": sess.session_id,
                    "game_id": sess.game_id,
                    "event_type": event_type,
                    "spoken": False,
                    "throttled": True,
                    "cooldown_remaining_s": round(max(0.0, min_gap - elapsed_since_last), 2),
                    "reply": "",
                    "emotion": "happy",
                    "audio_wav_b64": "",
                    "memory_saved": saved_mem,
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                }
            )

        frames = _parse_api_frames(payload.get("frames"))
        eff_ctx = sess.merged_game_context(incoming_ctx)
        prompt_text = (
            f"【游戏实时事件：{event_type}】{summary}。"
            "请以陪玩好朋友的口吻，用1句不超过30字的生动中文即时鼓励、解说或给一个小提醒！"
        )
        turn_in = _build_sandboxed_turn_input(
            sess,
            user_text=prompt_text,
            frames=frames,
            game_context=eff_ctx,
            output_length_mode="short",
        )
        decision = await runtime.router.slow_reason(
            f"game_evt:{sess.session_id}",
            turn_in,
            reason=f"game_event:{event_type}",
            backend="local_qwen4",
            allow_cloud_fallback=False,
            tool_executor=None,
        )
        sess.last_spoken_event_at = time.time()
        if not is_ephemeral:
            sess.append_history(f"[事件:{event_type}] {summary}", decision.reply)

        audio_wav_b64, tts_engine, tts_ms = await _synthesize_optional_audio(
            decision.reply,
            sess,
            want_audio=want_audio,
        )
        return JSONResponse(
            {
                "ok": True,
                "session_id": sess.session_id,
                "game_id": sess.game_id,
                "event_type": event_type,
                "spoken": True,
                "throttled": False,
                "cooldown_remaining_s": 0.0,
                "reply": decision.reply,
                "emotion": decision.emotion,
                "vision_lens_badge": decision.vision_lens_badge,
                "audio_wav_b64": audio_wav_b64,
                "tts_engine": tts_engine,
                "tts_ms": tts_ms,
                "memory_saved": saved_mem,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        )

    @router.get("/memory/{game_id}")
    async def list_game_memory_api(
        game_id: str,
        member_id: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=50),
    ):
        gid = _validate_game_id(game_id)
        if not gid:
            return JSONResponse({"ok": False, "error": "无效的 game_id"}, status_code=400)
        member = runtime.store.resolve_member(member_id)
        items = runtime.store.list_game_memories(member_id=member.member_id, game_id=gid, limit=limit)
        return JSONResponse({"ok": True, "member_id": member.member_id, "game_id": gid, "memories": items})

    @router.post("/memory/{game_id}")
    async def save_game_memory_api(game_id: str, payload: dict[str, Any] = Body(...)):
        gid = _validate_game_id(game_id)
        if not gid:
            return JSONResponse({"ok": False, "error": "无效的 game_id"}, status_code=400)
        mem_key = str(payload.get("mem_key") or payload.get("key") or "").strip()
        if not mem_key or not _MEM_KEY_RE.fullmatch(mem_key):
            return JSONResponse({"ok": False, "error": "mem_key 需为 1-64 位字母数字或 _ . : -"}, status_code=400)
        content = str(payload.get("content") or "").strip()
        if not content:
            return JSONResponse({"ok": False, "error": "content 不能为空"}, status_code=400)
        category = str(payload.get("category") or "note").strip().lower()
        if category not in ("achievement", "preference", "progress", "note"):
            category = "note"
        member = runtime.store.resolve_member(str(payload.get("member_id") or "").strip() or None)
        saved = runtime.store.save_game_memory(
            member_id=member.member_id,
            game_id=gid,
            mem_key=mem_key,
            category=category,
            content=content,
        )
        return JSONResponse({"ok": True, "memory": saved})

    @router.delete("/memory/{game_id}/{mem_key}")
    async def delete_game_memory_api(
        game_id: str,
        mem_key: str,
        member_id: str | None = Query(default=None),
    ):
        gid = _validate_game_id(game_id)
        if not gid:
            return JSONResponse({"ok": False, "error": "无效的 game_id"}, status_code=400)
        member = runtime.store.resolve_member(member_id)
        deleted = runtime.store.delete_game_memory(member_id=member.member_id, game_id=gid, mem_key=mem_key)
        if not deleted:
            return JSONResponse({"ok": False, "error": "未找到对应的游戏记忆"}, status_code=404)
        return JSONResponse({"ok": True, "member_id": member.member_id, "game_id": gid, "mem_key": mem_key})

    return router, registry
