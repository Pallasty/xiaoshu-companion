"""Local ASR engine: Qwen3-ASR-0.6B HTTP (WX3200 Vulkan0) with SenseVoiceSmall CPU & faster-whisper fallback."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import subprocess
import time
import urllib.request
import uuid
import wave
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import SETTINGS
from .rust_media import RUST_MEDIA

logger = logging.getLogger("xiaoshu.asr")

HTTP_FALLBACK_COOLDOWN_S = 15.0


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    elapsed_ms: int
    emotion: str = ""
    engine: str = "sensevoice"


# Only correct homophones when the surrounding words make the intended term clear.
_ASR_CORRECTIONS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"绘画(?=(?:会|都|就|也|还|又|自动|频繁|经常|总是|总|被)*(?:锁定|锁住|上锁|断开|中断|断线))", "会话"),
        (r"(?:绘画)(?=记录|模式|锁定|历史|中断|断线)", "会话"),
        (r"(?<=切换)绘画", "会话"),
        (r"(?:声纹|生文|升文|深文|声文)(?=识别|录制|录入|登记|锁定|验证|解锁|匹配|不准|无效)", "声纹"),
        (r"(?<=录制)(?:生文|升文|深文|声文)", "声纹"),
        (r"(?<=录入)(?:生文|升文|深文|声文)", "声纹"),
        (r"安桥(?:功放|公放|工放|攻放|供放)", "安桥功放"),
        (r"(?<=客厅)(?:公放|工放|攻放|供放)", "功放"),
        (r"(?<=的)(?:公放|工放)(?=状态|音量)", "功放"),
        (r"(?:公放|工放|攻放)(?=静音|音量|状态|开机|关机)", "功放"),
    )
)


def correct_household_terms(text: str) -> str:
    for pattern, replacement in _ASR_CORRECTIONS:
        text = pattern.sub(replacement, text)
    return text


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


def encode_float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float32 samples in [-1, 1] into a 16-bit PCM WAV payload."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _build_multipart_wav_request(
    url: str,
    wav_bytes: bytes,
    *,
    language: str = "zh",
    filename: str = "audio.wav",
) -> urllib.request.Request:
    boundary = f"----xiaoshuAsr{uuid.uuid4().hex}"
    parts = [
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8"),
        wav_bytes,
        b"\r\n",
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="language"\r\n\r\n'
            f"{language}\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8"),
    ]
    body = b"".join(parts)
    return urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )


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
    """Thread-safe lazy loader supporting Qwen3-ASR HTTP (primary) + SenseVoiceSmall ONNX int8 + faster-whisper."""

    def __init__(
        self,
        backend: str = SETTINGS.asr_backend,
        sensevoice_model: Path = SETTINGS.sensevoice_model,
        sensevoice_tokens: Path = SETTINGS.sensevoice_tokens,
        sensevoice_threads: int = SETTINGS.sensevoice_threads,
        whisper_model: str = SETTINGS.whisper_model,
        whisper_dir: Path = SETTINGS.whisper_dir,
        whisper_threads: int = SETTINGS.whisper_cpu_threads,
        qwen3_asr_url: str = SETTINGS.qwen3_asr_url,
        qwen3_asr_health_url: str = SETTINGS.qwen3_asr_health_url,
        qwen3_asr_timeout_s: float = SETTINGS.qwen3_asr_timeout_s,
        qwen3_asr_max_duration_s: float = SETTINGS.qwen3_asr_max_duration_s,
    ) -> None:
        self.backend = (backend or "sensevoice").strip().lower()
        self.sensevoice_model = sensevoice_model
        self.sensevoice_tokens = sensevoice_tokens
        self.sensevoice_threads = sensevoice_threads
        self.whisper_model = whisper_model
        self.whisper_dir = whisper_dir
        self.whisper_threads = whisper_threads
        self.qwen3_asr_url = qwen3_asr_url
        self.qwen3_asr_health_url = qwen3_asr_health_url
        self.qwen3_asr_timeout_s = qwen3_asr_timeout_s
        self.qwen3_asr_max_duration_s = qwen3_asr_max_duration_s
        self._active_engine: str = ""
        self._sensevoice = None
        self._whisper = None
        self._http_cooldown_until: float = 0.0
        self._lock = asyncio.Lock()

    def _use_qwen3_http(self) -> bool:
        return self.backend in ("qwen3_http", "qwen3", "crispasr") and bool(self.qwen3_asr_url)

    def _probe_qwen3_health_sync(self) -> bool:
        if not self._use_qwen3_http() or not self.qwen3_asr_health_url:
            return False
        try:
            with urllib.request.urlopen(self.qwen3_asr_health_url, timeout=2.0) as resp:
                ok = 200 <= getattr(resp, "status", 200) < 300
                if ok:
                    self._http_cooldown_until = 0.0
                return ok
        except Exception as exc:
            logger.warning("Qwen3-ASR HTTP health probe failed (%s); will fall back to CPU ASR", exc)
            self._http_cooldown_until = time.monotonic() + HTTP_FALLBACK_COOLDOWN_S
            return False

    def _transcribe_qwen3_http_sync(
        self,
        norm_samples: np.ndarray,
        duration_s: float,
        t0: float,
    ) -> TranscriptResult:
        wav_bytes = encode_float32_to_wav_bytes(norm_samples, sample_rate=16000)
        req = _build_multipart_wav_request(self.qwen3_asr_url, wav_bytes, language="zh")
        with urllib.request.urlopen(req, timeout=self.qwen3_asr_timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw) if raw.strip() else {}
        text = str(payload.get("text") or "").strip()
        lang = str(payload.get("language") or "zh").strip().lower() or "zh"
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return TranscriptResult(
            text=text,
            language=lang,
            duration_s=round(duration_s, 2),
            elapsed_ms=elapsed_ms,
            engine="qwen3_asr",
        )

    def _ensure_local_loaded_sync(self) -> str:
        if self._active_engine:
            return self._active_engine

        if (
            self.backend in ("sensevoice", "qwen3_http", "qwen3", "crispasr")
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

    # Backwards-compatible alias
    def _ensure_loaded_sync(self) -> str:
        return self._ensure_local_loaded_sync()

    def _warmup_sync(self) -> None:
        if self._use_qwen3_http():
            healthy = self._probe_qwen3_health_sync()
            if healthy:
                logger.info("Qwen3-ASR HTTP backend healthy at %s", self.qwen3_asr_url)
        # Preload local CPU fallback (SenseVoiceSmall) so fallback is instant with zero cold-load stall.
        self._ensure_local_loaded_sync()

    async def warmup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._warmup_sync)

    def _transcribe_sync(self, audio_bytes: bytes, mime_type: str, *, preview: bool = False) -> TranscriptResult:
        t0 = time.perf_counter()
        samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type)
        if duration_s < 0.2 or float(np.max(np.abs(samples))) < 0.004:
            default_eng = (
                "sensevoice"
                if preview
                else ("qwen3_asr" if self._use_qwen3_http() else (self._active_engine or self.backend))
            )
            return TranscriptResult(text="", language="zh", duration_s=duration_s, elapsed_ms=0, engine=default_eng)

        norm_samples = normalize_audio_samples(samples)

        # Live captions stay on CPU SenseVoice so WX3200 remains free for the final utterance.
        if self._use_qwen3_http() and not preview:
            now = time.monotonic()
            if duration_s > self.qwen3_asr_max_duration_s:
                logger.info(
                    "Audio duration %.2fs exceeds Qwen3-ASR WX3200 cap (%.1fs); routing to CPU ASR",
                    duration_s,
                    self.qwen3_asr_max_duration_s,
                )
            elif now >= self._http_cooldown_until:
                try:
                    return self._transcribe_qwen3_http_sync(norm_samples, duration_s, t0)
                except Exception as exc:
                    self._http_cooldown_until = time.monotonic() + HTTP_FALLBACK_COOLDOWN_S
                    logger.warning(
                        "Qwen3-ASR HTTP failed (%s); falling back to CPU ASR for %.0fs",
                        exc,
                        HTTP_FALLBACK_COOLDOWN_S,
                    )

        engine = self._ensure_local_loaded_sync()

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
            initial_prompt="你好，小舒，小树，铃帘，客厅，书房，厨房，安桥功放，会话，声纹，锁定，白名单。以下是小朋友和家长的普通话日常对话。",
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

    async def transcribe(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        *,
        preview: bool = False,
    ) -> TranscriptResult:
        result = await asyncio.to_thread(self._transcribe_sync, audio_bytes, mime_type, preview=preview)
        corrected = correct_household_terms(result.text)
        return replace(result, text=corrected) if corrected != result.text else result

    async def transcribe_preview(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> TranscriptResult:
        """CPU-only live caption path used by audio_partial while the child is still speaking."""
        return await self.transcribe(audio_bytes, mime_type=mime_type, preview=True)
