#!/usr/bin/env python3
"""Live end-to-end smoke test against the running Stage 1 HTTPS + WSS server."""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import sys
import time
from pathlib import Path

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.tts import LocalMandarinTtsEngine


async def main() -> None:
    base = "https://127.0.0.1:8443"
    ws_url = "wss://127.0.0.1:8443/ws/companion"
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    # 1. Check /healthz
    async with httpx.AsyncClient(verify=False, timeout=5.0) as client:
        r = await client.get(f"{base}/healthz")
        r.raise_for_status()
        health = r.json()
        print("[1/4] /healthz:", json.dumps(health, ensure_ascii=False))
        assert health["ok"] is True
        assert health["fast_llm_ok"] is True, "MI50 fast LLM must be healthy"

    # 2. Generate a real Mandarin speech WAV clip locally so we test FULL audio -> ASR -> MI50 -> TTS!
    tts = LocalMandarinTtsEngine()
    sample_wav, _ = await tts.synthesize("你好小树，今天天气真好呀！")
    sample_b64 = base64.b64encode(sample_wav).decode("ascii")

    async with websockets.connect(ws_url, ssl=ssl_ctx, max_size=16 * 1024 * 1024) as ws:
        ready = json.loads(await ws.recv())
        print("[2/4] WS ready:", ready["session_id"], "fast_llm_ok=", ready["fast_llm_ok"], "cloud=", ready["cloud_backend"])
        assert ready["type"] == "ready"

        # 3. Full audio turn (Audio -> Whisper ASR -> MI50 Fast Route -> Kokoro TTS)
        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "audio_turn", "mime_type": "audio/wav", "audio_b64": sample_b64}))
        transcript = ""
        reply_text = ""
        audio_chunks = 0
        route = ""
        first_audio_ms = None
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=45.0))
            if ev["type"] == "transcript":
                transcript = ev["text"]
                print(f"      ASR ({ev['elapsed_ms']}ms): {transcript}")
            elif ev["type"] == "assistant_text":
                reply_text = ev["text"]
                route = f"{ev['route']}/{ev['phase']}"
                print(f"      LLM ({route}, {ev['elapsed_ms']}ms): {reply_text}")
            elif ev["type"] == "audio_chunk":
                audio_chunks += 1
                if first_audio_ms is None:
                    first_audio_ms = int((time.perf_counter() - t0) * 1000)
            elif ev["type"] == "turn_done":
                break
        total_ms = int((time.perf_counter() - t0) * 1000)
        print(f"[3/4] Audio round-trip OK: first_audio={first_audio_ms}ms total={total_ms}ms chunks={audio_chunks}")
        assert transcript, "Expected non-empty Mandarin ASR transcript"
        assert reply_text, "Expected non-empty reply"
        assert audio_chunks >= 1, "Expected synthesized TTS WAV chunk"

        # 4. Deterministic emergency stop check
        await ws.send(json.dumps({"type": "text_turn", "text": "停下"}))
        stopped = False
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            if ev["type"] == "stopped":
                stopped = True
                print("[4/4] Deterministic stop OK:", ev["reason"])
                break
        assert stopped

    # Parent status check
    async with httpx.AsyncClient(verify=False, timeout=5.0) as client:
        ps = (await client.get(f"{base}/api/parent/status")).json()
        print("Parent stats:", json.dumps(ps["stats"], ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
