"""Local offline Mandarin TTS backed by Kokoro v1.0 ONNX + misaki ZHG2P."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import time
import urllib.request
import wave
from collections import OrderedDict
from pathlib import Path

import jieba
import numpy as np
import onnxruntime as ort

from .config import SETTINGS

logger = logging.getLogger("xiaoshu.tts")

SAMPLE_RATE = 24000
KOKORO_MAX_PHONEMES = 400
SILENCE_THRESHOLD_DBFS = -45.0
SILENCE_THRESHOLD_AMP = 10.0 ** (SILENCE_THRESHOLD_DBFS / 20.0)
PHRASE_CACHE_MAX_CHARS = 40
PHRASE_CACHE_MAXSIZE = 128

TTS_ENGINE_MODES = ("kokoro", "dual_story", "omnivoice")
DEFAULT_OMNIVOICE_URL = os.environ.get("XIAOSHU_OMNIVOICE_URL", "http://127.0.0.1:18083/v1/audio/speech")
OMNIVOICE_TIMEOUT_S = float(os.environ.get("XIAOSHU_OMNIVOICE_TIMEOUT_S", "25"))

AVAILABLE_VOICES = (
    "zf_xiaoxiao",
    "zf_xiaobei",
    "zf_xiaoni",
    "zf_xiaoyi",
    "zm_yunxi",
    "zm_yunjian",
    "zm_yunxia",
    "zm_yunyang",
)

_SENTENCE_END_PUNCT = ("。", "！", "？", ".", "!", "?")
_CLAUSE_PAUSE_PUNCT = ("，", ",", "、", "；", ";", "：", ":")


def load_kokoro_vocab(source_path: Path) -> dict[str, int]:
    """Read the 114-token Kokoro phoneme vocabulary from AB's kokoro.rs."""
    code = source_path.read_text(encoding="utf-8")
    table = code.split("pub const KOKORO_VOCAB:")[1].split("];", 1)[0]
    vocab = {
        re.sub(r"\\u\{(\w+)\}", lambda m: chr(int(m[1], 16)), key): int(number)
        for key, number in re.findall(r"\('(.+?)', (\d+)\)", table)
    }
    if len(vocab) != 114:
        raise ValueError(f"Unexpected Kokoro vocab size: {len(vocab)}")
    return vocab


def trim_and_pad_audio(
    samples: np.ndarray,
    text: str = "",
    sample_rate: int = SAMPLE_RATE,
    threshold: float = SILENCE_THRESHOLD_AMP,
    lead_margin_ms: int = 70,
    tail_margin_ms: int = 60,
) -> np.ndarray:
    """Trim excessive leading/trailing silence and append natural punctuation-aware pause."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    voiced = np.flatnonzero(np.abs(arr) >= threshold)
    if voiced.size == 0:
        return arr

    lead_samples = int(sample_rate * lead_margin_ms / 1000)
    tail_samples = int(sample_rate * tail_margin_ms / 1000)

    start = max(0, int(voiced[0]) - lead_samples)
    end = min(arr.size, int(voiced[-1]) + 1 + tail_samples)
    trimmed = arr[start:end].copy()

    # Apply a subtle 5 ms fade at boundaries to avoid clicks when concatenated/scheduled.
    fade = min(int(sample_rate * 0.005), trimmed.size // 2)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]

    # Append clean punctuation-aware trailing pause (~150 ms comma/semicolon, ~300 ms period/!?).
    stripped = text.rstrip()
    if stripped.endswith(_SENTENCE_END_PUNCT):
        target_pause_ms = 300
    elif stripped.endswith(_CLAUSE_PAUSE_PUNCT):
        target_pause_ms = 150
    else:
        target_pause_ms = 120

    existing_tail_samples = max(0, end - (int(voiced[-1]) + 1))
    target_pause_samples = int(sample_rate * target_pause_ms / 1000)
    extra_pad = max(0, target_pause_samples - existing_tail_samples)
    if extra_pad > 0:
        trimmed = np.concatenate([trimmed, np.zeros(extra_pad, dtype=np.float32)])

    return trimmed


def split_text_for_phoneme_limit(text: str) -> tuple[str, str]:
    """Split text near its midpoint on punctuation or whitespace to stay under Kokoro's phoneme cap."""
    s = text.strip()
    if len(s) <= 1:
        return s, ""

    mid = len(s) // 2
    best_idx = -1
    best_dist = len(s)
    for i, ch in enumerate(s):
        if ch in "。！？!?；;，,、：: " and 1 <= i < len(s) - 1:
            dist = abs(i - mid)
            if dist < best_dist:
                best_dist = dist
                best_idx = i

    if best_idx != -1:
        left = s[: best_idx + 1].strip()
        right = s[best_idx + 1 :].strip()
        if left and right:
            return left, right

    return s[:mid].strip(), s[mid:].strip()


def float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float32 audio in [-1, 1] to 16-bit PCM WAV bytes."""
    clipped = np.clip(samples.reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class LocalMandarinTtsEngine:
    """Offline Kokoro v1.0 Mandarin synthesizer running on Xeon CPU."""

    def __init__(
        self,
        model_path: Path = SETTINGS.kokoro_model,
        voices_path: Path = SETTINGS.kokoro_voices,
        vocab_source: Path = SETTINGS.kokoro_vocab_source,
        voice: str = SETTINGS.tts_voice,
        speed: float = SETTINGS.tts_speed,
        threads: int = SETTINGS.tts_threads,
        cache_dir: Path = SETTINGS.runtime_dir / "cache",
        phrase_cache_maxsize: int = PHRASE_CACHE_MAXSIZE,
    ) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self.vocab_source = vocab_source
        self.voice = voice if voice in AVAILABLE_VOICES else "zf_xiaoxiao"
        self.speed = max(0.85, min(1.25, speed))
        self.threads = threads
        self.cache_dir = cache_dir
        self._session: ort.InferenceSession | None = None
        self._styles: dict[str, np.ndarray] = {}
        self._vocab: dict[str, int] = {}
        self._g2p = None
        self._lock = asyncio.Lock()
        self._phrase_cache_maxsize = max(0, phrase_cache_maxsize)
        self._phrase_cache: OrderedDict[tuple[str, str, float], bytes] = OrderedDict()

    def _ensure_loaded_sync(self) -> None:
        if self._session is not None:
            return
        from misaki.zh import ZHG2P

        t0 = time.perf_counter()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._vocab = load_kokoro_vocab(self.vocab_source)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.model_path),
            opts,
            providers=["CPUExecutionProvider"],
        )
        with np.load(str(self.voices_path), allow_pickle=False) as bank:
            for name in AVAILABLE_VOICES:
                if name in bank:
                    self._styles[name] = np.array(bank[name], dtype=np.float32)

        jieba.setLogLevel(logging.ERROR)
        jieba.dt.tmp_dir = str(self.cache_dir)
        jieba.initialize()
        self._g2p = ZHG2P()
        logger.info("Loaded Kokoro Mandarin TTS (%s) in %.2fs", self.voice, time.perf_counter() - t0)

    async def warmup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._ensure_loaded_sync)

    def _cache_get(self, key: tuple[str, str, float]) -> bytes | None:
        if self._phrase_cache_maxsize <= 0:
            return None
        val = self._phrase_cache.get(key)
        if val is not None:
            self._phrase_cache.move_to_end(key)
        return val

    def _cache_put(self, key: tuple[str, str, float], wav_bytes: bytes) -> None:
        if self._phrase_cache_maxsize <= 0:
            return
        self._phrase_cache[key] = wav_bytes
        self._phrase_cache.move_to_end(key)
        while len(self._phrase_cache) > self._phrase_cache_maxsize:
            self._phrase_cache.popitem(last=False)

    def _run_kokoro_tokens(self, token_ids: list[int], chosen_voice: str, pace: float) -> np.ndarray:
        assert self._session is not None
        bank = self._styles[chosen_voice]
        style_idx = min(max(len(token_ids) - 2, 0), bank.shape[0] - 1)
        style = bank[style_idx]
        if style.ndim == 1:
            style = style[None, :]
        audio = self._session.run(
            None,
            {
                "tokens": np.array([token_ids], dtype=np.int64),
                "style": style.astype(np.float32),
                "speed": np.array([pace], dtype=np.float32),
            },
        )[0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def _synthesize_samples_sync(
        self,
        text: str,
        chosen_voice: str,
        pace: float,
        depth: int = 0,
    ) -> np.ndarray:
        assert self._g2p is not None
        phonemes, _ = self._g2p(text)
        inner_ids = [self._vocab[ch] for ch in phonemes if ch in self._vocab]
        if not inner_ids:
            raise ValueError(f"No valid Kokoro phonemes for text: {text!r}")

        # Guard against Kokoro's 510-phoneme silent truncation by splitting safely before inference.
        if len(inner_ids) > KOKORO_MAX_PHONEMES and len(text.strip()) > 1 and depth < 4:
            left, right = split_text_for_phoneme_limit(text)
            if left and right:
                a1 = self._synthesize_samples_sync(left, chosen_voice, pace, depth=depth + 1)
                a2 = self._synthesize_samples_sync(right, chosen_voice, pace, depth=depth + 1)
                return np.concatenate([a1, a2])

        if len(inner_ids) > 508:
            inner_ids = inner_ids[:508]
        token_ids = [0] + inner_ids + [0]
        raw_audio = self._run_kokoro_tokens(token_ids, chosen_voice, pace)
        return trim_and_pad_audio(raw_audio, text=text, sample_rate=SAMPLE_RATE)

    def _synthesize_sync(self, text: str, voice: str | None = None, speed: float | None = None) -> tuple[bytes, int]:
        self._ensure_loaded_sync()
        assert self._session is not None and self._g2p is not None

        chosen_voice = voice if voice in self._styles else self.voice
        pace = max(0.85, min(1.25, speed if speed is not None else self.speed))
        cache_key = (text, chosen_voice, round(pace, 2))
        if len(text) <= PHRASE_CACHE_MAX_CHARS:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached, 0

        t0 = time.perf_counter()
        samples = self._synthesize_samples_sync(text, chosen_voice, pace)
        wav_bytes = float32_to_wav_bytes(samples, SAMPLE_RATE)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        if len(text) <= PHRASE_CACHE_MAX_CHARS:
            self._cache_put(cache_key, wav_bytes)

        return wav_bytes, elapsed_ms

    def _synthesize_omnivoice_sync(self, text: str) -> tuple[bytes, int]:
        payload = json.dumps({
            "input": text,
            "response_format": "wav",
            "seed": 42,
        }).encode("utf-8")
        req = urllib.request.Request(
            DEFAULT_OMNIVOICE_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=OMNIVOICE_TIMEOUT_S) as resp:
            wav_bytes = resp.read()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if not wav_bytes.startswith(b"RIFF") or len(wav_bytes) < 64:
            raise ValueError(f"Invalid OmniVoice WAV payload ({len(wav_bytes)} bytes)")
        return wav_bytes, elapsed_ms

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        *,
        engine: str = "kokoro",
    ) -> tuple[bytes, int]:
        if engine == "omnivoice":
            try:
                return await asyncio.to_thread(self._synthesize_omnivoice_sync, text)
            except Exception as exc:
                logger.warning("OmniVoice synthesis failed (%s); falling back to Kokoro", exc)
        async with self._lock:
            return await asyncio.to_thread(self._synthesize_sync, text, voice, speed)
