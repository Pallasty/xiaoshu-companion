"""Local offline Mandarin TTS backed by Kokoro v1.0 ONNX + misaki ZHG2P."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
import wave
from pathlib import Path

import jieba
import numpy as np
import onnxruntime as ort

from .config import SETTINGS

logger = logging.getLogger("xiaoshu.tts")

SAMPLE_RATE = 24000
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

    def _synthesize_sync(self, text: str, voice: str | None = None, speed: float | None = None) -> tuple[bytes, int]:
        self._ensure_loaded_sync()
        assert self._session is not None and self._g2p is not None

        t0 = time.perf_counter()
        phonemes, _ = self._g2p(text)
        token_ids = [0] + [self._vocab[ch] for ch in phonemes if ch in self._vocab] + [0]
        if len(token_ids) <= 2:
            raise ValueError(f"No valid Kokoro phonemes for text: {text!r}")

        # Kokoro v1.0 supports up to 510 phonemes per forward pass.
        if len(token_ids) > 510:
            token_ids = token_ids[:509] + [0]

        chosen_voice = voice if voice in self._styles else self.voice
        bank = self._styles[chosen_voice]
        style_idx = min(max(len(token_ids) - 2, 0), bank.shape[0] - 1)
        style = bank[style_idx]
        if style.ndim == 1:
            style = style[None, :]

        pace = max(0.85, min(1.25, speed if speed is not None else self.speed))
        audio = self._session.run(
            None,
            {
                "tokens": np.array([token_ids], dtype=np.int64),
                "style": style.astype(np.float32),
                "speed": np.array([pace], dtype=np.float32),
            },
        )[0]
        wav_bytes = float32_to_wav_bytes(audio, SAMPLE_RATE)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return wav_bytes, elapsed_ms

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> tuple[bytes, int]:
        return await asyncio.to_thread(self._synthesize_sync, text, voice, speed)
