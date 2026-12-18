"""Local CPU Mandarin ASR backed by faster-whisper (int8)."""

from __future__ import annotations

import asyncio
import io
import logging
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SETTINGS

logger = logging.getLogger("xiaoshu.asr")


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    elapsed_ms: int


def decode_audio_to_16k_float32(audio_bytes: bytes, mime_type: str = "audio/wav") -> tuple[np.ndarray, float]:
    """Decode WAV (fast path) or browser audio (webm/ogg/mp4 via ffmpeg) to 16kHz mono float32."""
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32), 0.0

    # Fast path: uncompressed PCM WAV generated directly by our WebAudio client.
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            if sampwidth == 2 and rate == 16000:
                samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    samples = samples.reshape(-1, channels).mean(axis=1)
                return samples, len(samples) / 16000.0
        except Exception as exc:
            logger.warning("Direct WAV parse failed (%s), falling back to ffmpeg", exc)

    # Fallback: decode any browser container (webm/opus, ogg, mp4) using ffmpeg.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed ({mime_type}): {proc.stderr.decode(errors='replace')}")
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, len(samples) / 16000.0


class LocalAsrEngine:
    """Thread-safe lazy loader around faster-whisper small (int8 CPU)."""

    def __init__(
        self,
        model_size: str = SETTINGS.whisper_model,
        download_root: Path = SETTINGS.whisper_dir,
        cpu_threads: int = SETTINGS.whisper_cpu_threads,
    ) -> None:
        self.model_size = model_size
        self.download_root = download_root
        self.cpu_threads = cpu_threads
        self._model = None
        self._lock = asyncio.Lock()

    def _ensure_loaded_sync(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self.download_root.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=self.cpu_threads,
                download_root=str(self.download_root),
            )
            logger.info("Loaded faster-whisper (%s) in %.2fs", self.model_size, time.perf_counter() - t0)
        return self._model

    async def warmup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._ensure_loaded_sync)

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> TranscriptResult:
        t0 = time.perf_counter()
        samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type)
        if duration_s < 0.2 or float(np.max(np.abs(samples))) < 0.004:
            return TranscriptResult(text="", language="zh", duration_s=duration_s, elapsed_ms=0)

        model = self._ensure_loaded_sync()
        segments, info = model.transcribe(
            samples,
            language="zh",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            initial_prompt="你好，小树。以下是7到12岁小朋友的普通话日常提问。",
            condition_on_previous_text=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return TranscriptResult(
            text=text,
            language=info.language or "zh",
            duration_s=round(duration_s, 2),
            elapsed_ms=elapsed_ms,
        )

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> TranscriptResult:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, mime_type)
