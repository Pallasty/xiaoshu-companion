"""Local CPU Mandarin ASR backed by SenseVoiceSmall ONNX int8 (default) with faster-whisper fallback."""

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
from .rust_media import RUST_MEDIA

logger = logging.getLogger("xiaoshu.asr")


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    elapsed_ms: int
    emotion: str = ""
    engine: str = "sensevoice"


def clean_tag(tag: str) -> str:
    """Convert SenseVoice tags like '<|HAPPY|>' or '<|zh|>' -> 'happy' / 'zh'."""
    return tag.strip().strip("<|>").lower()


def normalize_audio_samples(samples: np.ndarray, target_peak: float = 0.72) -> np.ndarray:
    """Remove DC offset and gently boost quiet far-field mic recordings without amplifying silence."""
    if samples.size == 0:
        return samples
    if RUST_MEDIA.active:
        res = RUST_MEDIA.normalize_and_vad_f32(samples, target_peak=target_peak, sample_rate=16000)
        if res is not None:
            return res[0]
    centered = samples.astype(np.float32) - float(np.mean(samples))
    peak = float(np.max(np.abs(centered)))
    if peak < 0.008:
        return centered
    gain = min(6.0, target_peak / peak)
    if gain <= 1.05:
        return centered
    return np.clip(centered * gain, -1.0, 1.0).astype(np.float32)


def decode_audio_to_16k_float32(audio_bytes: bytes, mime_type: str = "audio/wav") -> tuple[np.ndarray, float]:
    """Decode WAV (Rust native fast path for any PCM/float rate & channels) or browser containers via ffmpeg."""
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32), 0.0

    # Fast path: uncompressed WAV (any sample rate 8k-96kHz, 8/16/24/32-bit PCM or float32, any channels).
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        if RUST_MEDIA.active:
            decoded = RUST_MEDIA.decode_wav_to_16k_f32(audio_bytes, target_rate=16000)
            if decoded is not None:
                return decoded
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
    """Thread-safe lazy loader supporting SenseVoiceSmall ONNX int8 (default) and faster-whisper."""

    def __init__(
        self,
        backend: str = SETTINGS.asr_backend,
        sensevoice_model: Path = SETTINGS.sensevoice_model,
        sensevoice_tokens: Path = SETTINGS.sensevoice_tokens,
        sensevoice_threads: int = SETTINGS.sensevoice_threads,
        whisper_model: str = SETTINGS.whisper_model,
        whisper_dir: Path = SETTINGS.whisper_dir,
        whisper_threads: int = SETTINGS.whisper_cpu_threads,
    ) -> None:
        self.backend = backend
        self.sensevoice_model = sensevoice_model
        self.sensevoice_tokens = sensevoice_tokens
        self.sensevoice_threads = sensevoice_threads
        self.whisper_model = whisper_model
        self.whisper_dir = whisper_dir
        self.whisper_threads = whisper_threads
        self._active_engine: str = ""
        self._sensevoice = None
        self._whisper = None
        self._lock = asyncio.Lock()

    def _ensure_loaded_sync(self) -> str:
        if self._active_engine:
            return self._active_engine

        if (
            self.backend == "sensevoice"
            and self.sensevoice_model.exists()
            and self.sensevoice_tokens.exists()
        ):
            try:
                import sherpa_onnx

                t0 = time.perf_counter()
                self._sensevoice = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(self.sensevoice_model),
                    tokens=str(self.sensevoice_tokens),
                    language="zh",
                    use_itn=True,
                    num_threads=self.sensevoice_threads,
                )
                self._active_engine = "sensevoice"
                logger.info(
                    "Loaded SenseVoiceSmall ONNX int8 (%d threads) in %.2fs",
                    self.sensevoice_threads,
                    time.perf_counter() - t0,
                )
                return self._active_engine
            except Exception as exc:
                logger.warning("SenseVoiceSmall load failed (%s), falling back to faster-whisper", exc)

        from faster_whisper import WhisperModel

        self.whisper_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        self._whisper = WhisperModel(
            self.whisper_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=self.whisper_threads,
            download_root=str(self.whisper_dir),
        )
        self._active_engine = "whisper"
        logger.info("Loaded faster-whisper (%s) in %.2fs", self.whisper_model, time.perf_counter() - t0)
        return self._active_engine

    async def warmup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._ensure_loaded_sync)

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str) -> TranscriptResult:
        t0 = time.perf_counter()
        samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type)
        if duration_s < 0.2 or float(np.max(np.abs(samples))) < 0.004:
            return TranscriptResult(text="", language="zh", duration_s=duration_s, elapsed_ms=0, engine=self._active_engine or self.backend)

        norm_samples = normalize_audio_samples(samples)
        engine = self._ensure_loaded_sync()

        if engine == "sensevoice" and self._sensevoice is not None:
            stream = self._sensevoice.create_stream()
            stream.accept_waveform(16000, norm_samples)
            self._sensevoice.decode_stream(stream)
            res = stream.result
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return TranscriptResult(
                text=(res.text or "").strip(),
                language=clean_tag(res.lang) or "zh",
                duration_s=round(duration_s, 2),
                elapsed_ms=elapsed_ms,
                emotion=clean_tag(res.emotion),
                engine="sensevoice",
            )

        assert self._whisper is not None
        segments, info = self._whisper.transcribe(
            norm_samples,
            language="zh",
            beam_size=3,
            best_of=2,
            vad_filter=True,
            initial_prompt="你好，小树，铃帘，客厅，书房，厨房，安桥功放。以下是小朋友和家长的普通话日常对话。",
            condition_on_previous_text=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return TranscriptResult(
            text=text,
            language=info.language or "zh",
            duration_s=round(duration_s, 2),
            elapsed_ms=elapsed_ms,
            engine="whisper",
        )

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> TranscriptResult:
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, mime_type)
