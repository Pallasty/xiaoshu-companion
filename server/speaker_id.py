"""Local-only speaker embedding (voiceprint) engine powered by sherpa-onnx 3D-Speaker.

- Runs strictly on local CPU; raw audio is never persisted or sent to the cloud.
- Uses L2-normalized 512-d embeddings and cosine similarity with both threshold and margin
  guards so low-confidence / ambiguous audio falls back to manual member selection.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .asr import decode_audio_to_16k_float32
from .config import SETTINGS

logger = logging.getLogger("xiaoshu.speaker_id")

MIN_SPEECH_DURATION_S = 0.55


@dataclass(frozen=True)
class SpeakerMatchResult:
    matched: bool
    member_id: str | None
    score: float
    second_best_score: float
    reason: str  # "matched" | "no_enrolled" | "audio_too_short" | "low_confidence" | "ambiguous" | "unavailable"
    elapsed_ms: int = 0
    candidate_id: str | None = None
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "member_id": self.member_id,
            "candidate_id": self.candidate_id or self.member_id,
            "score": round(self.score, 4),
            "second_best_score": round(self.second_best_score, 4),
            "reason": self.reason,
            "elapsed_ms": self.elapsed_ms,
        }


def trim_leading_trailing_silence(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    pad_ms: int = 120,
) -> np.ndarray:
    """Trim leading/trailing silence so press-and-hold padding does not dilute speaker embeddings."""
    if samples.size == 0:
        return samples
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = samples.size // frame_len
    if n_frames < 5:
        return samples
    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 0.008:
        return samples
    thresh = max(0.010, peak * 0.12)
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return samples
    pad_frames = max(1, int(pad_ms / frame_ms))
    start_f = max(0, int(active[0]) - pad_frames)
    end_f = min(n_frames, int(active[-1]) + 1 + pad_frames)
    trimmed = samples[start_f * frame_len : end_f * frame_len]
    # Fall back to original waveform if trimmed segment is too short for a stable embedding.
    if trimmed.size < int(sample_rate * MIN_SPEECH_DURATION_S):
        return samples
    return trimmed


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return arr / norm


def match_embedding(
    probe: np.ndarray,
    enrolled_by_member: dict[str, list[list[float]]],
    *,
    threshold: float = SETTINGS.speaker_threshold,
    margin: float = SETTINGS.speaker_margin,
) -> SpeakerMatchResult:
    """Compare a probe embedding against per-member enrolled centroids with threshold + margin guards."""
    valid_members = {mid: vecs for mid, vecs in enrolled_by_member.items() if vecs}
    if not valid_members:
        return SpeakerMatchResult(False, None, 0.0, 0.0, "no_enrolled")

    probe_n = l2_normalize(probe)
    if float(np.linalg.norm(probe_n)) <= 1e-8:
        return SpeakerMatchResult(False, None, 0.0, 0.0, "low_confidence")

    scored: list[tuple[float, str]] = []
    for mid, vecs in valid_members.items():
        mat = np.stack([l2_normalize(np.asarray(v, dtype=np.float32)) for v in vecs], axis=0)
        centroid = l2_normalize(np.mean(mat, axis=0))
        if centroid.shape != probe_n.shape:
            continue
        centroid_sim = float(np.dot(probe_n, centroid))
        # Blend with strongest individual sample to stay robust across child pitch/tone variation
        # while keeping centroid dominance (for 1 sample, blended == centroid_sim).
        best_sample_sim = float(np.max(mat @ probe_n))
        sim = max(centroid_sim, 0.70 * centroid_sim + 0.30 * best_sample_sim)
        # Samples recorded on different devices may form separate groups.
        # Compare against consistent groups without lowering the decision threshold.
        if len(mat) > 1:
            for i in range(len(mat)):
                group = [j for j in range(len(mat)) if float(np.dot(mat[i], mat[j])) >= 0.45]
                if len(group) >= 2:
                    group_centroid = l2_normalize(np.mean(mat[group], axis=0))
                    sim = max(sim, float(np.dot(probe_n, group_centroid)))
                else:
                    # A distinct single sample needs stronger evidence.
                    sim = max(sim, float(np.dot(probe_n, mat[i])) - 0.08)
        scored.append((sim, mid))

    if not scored:
        return SpeakerMatchResult(False, None, 0.0, 0.0, "no_enrolled")

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_id = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0

    if best_score < threshold:
        return SpeakerMatchResult(False, None, best_score, second_score, "low_confidence", candidate_id=best_id)
    if len(scored) > 1 and (best_score - second_score) < margin:
        return SpeakerMatchResult(False, None, best_score, second_score, "ambiguous", candidate_id=best_id)
    return SpeakerMatchResult(True, best_id, best_score, second_score, "matched", candidate_id=best_id)


class LocalSpeakerIdEngine:
    """Lazy-loaded local sherpa-onnx speaker embedding extractor."""

    def __init__(
        self,
        model_path: Path = SETTINGS.speaker_model,
        *,
        num_threads: int = SETTINGS.speaker_threads,
        threshold: float = SETTINGS.speaker_threshold,
        margin: float = SETTINGS.speaker_margin,
    ) -> None:
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.threshold = threshold
        self.margin = margin
        self._extractor: Any = None
        self._lock = asyncio.Lock()

    def is_model_present(self) -> bool:
        return self.model_path.exists()

    def _load_sync(self) -> None:
        if self._extractor is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Speaker model not found: {self.model_path}")
        import sherpa_onnx

        t0 = time.perf_counter()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=self.num_threads,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        logger.info(
            "Local speaker embedding model loaded in %.2fs (%s)",
            time.perf_counter() - t0,
            self.model_path.name,
        )

    async def warmup(self) -> None:
        if not self.is_model_present():
            logger.info("Speaker model not present at %s; skipping voiceprint warmup", self.model_path)
            return
        async with self._lock:
            await asyncio.to_thread(self._load_sync)

    def _extract_sync(self, audio_bytes: bytes, mime_type: str) -> tuple[np.ndarray | None, float, int]:
        self._load_sync()
        t0 = time.perf_counter()
        samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type=mime_type)
        if duration_s < MIN_SPEECH_DURATION_S or samples.size == 0:
            return None, duration_s, int((time.perf_counter() - t0) * 1000)
        trimmed = trim_leading_trailing_silence(samples, sample_rate=16000)
        # Quiet phone recordings: remove DC offset and gently raise low-level speech.
        trimmed = np.asarray(trimmed, dtype=np.float32)
        if trimmed.size:
            centered = trimmed - float(np.mean(trimmed))
            peak = float(np.max(np.abs(centered)))
            if 0.008 <= peak < 0.25:
                trimmed = centered * min(4.0, 0.5 / peak)
        duration_s = len(trimmed) / 16000.0
        stream = self._extractor.create_stream()
        stream.accept_waveform(16000, trimmed.astype(np.float32, copy=False))
        stream.input_finished()
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return l2_normalize(emb), duration_s, int((time.perf_counter() - t0) * 1000)

    async def extract_embedding(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
    ) -> tuple[list[float] | None, float, int]:
        async with self._lock:
            vec, dur, ms = await asyncio.to_thread(self._extract_sync, audio_bytes, mime_type)
        if vec is None:
            return None, dur, ms
        return [float(x) for x in vec.tolist()], dur, ms

    async def identify(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        enrolled: dict[str, list[list[float]]],
    ) -> SpeakerMatchResult:
        if not enrolled or not any(enrolled.values()):
            return SpeakerMatchResult(False, None, 0.0, 0.0, "no_enrolled", 0)
        if not self.is_model_present():
            return SpeakerMatchResult(False, None, 0.0, 0.0, "unavailable", 0)
        try:
            async with self._lock:
                vec, dur, ms = await asyncio.to_thread(self._extract_sync, audio_bytes, mime_type)
        except Exception as exc:
            logger.warning("Speaker embedding extraction failed: %s", exc)
            return SpeakerMatchResult(False, None, 0.0, 0.0, "unavailable", 0)

        if vec is None:
            return SpeakerMatchResult(False, None, 0.0, 0.0, "audio_too_short", ms, duration_s=dur)

        res = match_embedding(vec, enrolled, threshold=self.threshold, margin=self.margin)
        return SpeakerMatchResult(
            matched=res.matched,
            member_id=res.member_id,
            score=res.score,
            second_best_score=res.second_best_score,
            reason=res.reason,
            elapsed_ms=ms,
            candidate_id=res.candidate_id,
            duration_s=dur,
        )
