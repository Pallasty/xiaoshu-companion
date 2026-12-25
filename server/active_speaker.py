"""Wave 4A: Living-Room Active Speaker Detection (LR-ASD ONNX, MIT) + Composite T1 Hint.

Resolves "who is currently speaking" among multiple live faces in a shared living
room by combining:
1. Direct `onnxruntime` CPU inference over the three MIT-licensed LR-ASD ONNX
   models (`audio_frontend.onnx`, `visual_frontend.onnx`, `av_backend.onnx`,
   ~3.2 MB total; NO `deeptalk-asd` package and NO non-commercial `inspireface`).
2. Existing 3B passive liveness gate (`liveness_passed=False` candidates are
   hard-rejected before speaker selection).
3. Optional `sherpa-onnx` voiceprint similarity fusion (boost when concordant,
   penalize when conflicting).

Hard authorization ceiling (fail-closed, non-negotiable):
- This module produces ONLY a T1 soft hint (current turn address, pacing/topic
  suggestion, multi-person living-room speaker disambiguation).
- It NEVER mints a 15-minute personal memory lock and NEVER grants parent/admin
  or L2 physical control authority.
- Raw audio and cropped face frames are processed strictly in memory and never
  persisted to disk, logs, or databases.
"""

from __future__ import annotations

import hashlib
import math
import os
import statistics
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

import cv2
import numpy as np
from scipy.fft import dct

MODEL_DIR_ENV = "XIAOSHU_LRASD_MODEL_DIR"
DEFAULT_MODEL_DIR = Path("/4TNVMe3/xiaoshu-companion-runtime/models/lrasd-v1")

# Pinned MIT-licensed LR-ASD ONNX SHA-256 digests (from huyyxy/DeepTalk-ASD v0.3.0).
LRASD_MODEL_SHA256: dict[str, str] = {
    "audio_frontend.onnx": "a1b55df7105fb730196b527f3e5c8d39f4ab38013a21d01c15404e870a8a5cb3",
    "visual_frontend.onnx": "af8e213b148d573008c14068ebb6255779b2cce1fef56416e276bd5f49ca6e29",
    "av_backend.onnx": "13ec6c03885e104b7bca0f30b0574f0e3ffc896ca6a7b9d71e75ca413c75eb55",
}

AUDIO_SAMPLE_RATE = 16000
VIDEO_FPS = 25
MFCC_FRAMES_PER_VIDEO_FRAME = 4  # 100 fps MFCC / 25 fps video
MFCC_NUM_CEP = 13
VISUAL_TARGET_SIZE = 224
VISUAL_CROP_SIZE = 112
LATENCY_WINDOW = 128

# Hard authorization ceiling. Callers must NEVER treat an active-speaker hint as a credential.
GRANTS_PERSONAL_MEMORY = False
GRANTS_ADMIN_OR_L2 = False
T1_HINT_ONLY = True


@dataclass(frozen=True)
class LatencySnapshot:
    samples: int
    p50_ms: float | None
    p95_ms: float | None


@dataclass(frozen=True)
class FaceTrackCandidate:
    """In-memory candidate face track for one utterance window. Never serialized."""

    track_id: str
    frames: Sequence[np.ndarray]
    member_id: str | None = None
    liveness_passed: bool = True
    voiceprint_similarity: float | None = None
    voiceprint_conflict: bool = False
    face_similarity: float | None = None


@dataclass(frozen=True)
class CandidateScore:
    track_id: str
    member_id: str | None
    liveness_passed: bool
    asd_score: float | None
    fused_score: float | None
    frames_used: int
    rejected_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "member_id": self.member_id,
            "liveness_passed": self.liveness_passed,
            "asd_score": round(self.asd_score, 4) if self.asd_score is not None else None,
            "fused_score": round(self.fused_score, 4) if self.fused_score is not None else None,
            "frames_used": self.frames_used,
            "rejected_reason": self.rejected_reason,
        }


@dataclass(frozen=True)
class ActiveSpeakerDecision:
    """T1-only active speaker disambiguation output. Contains zero raw media."""

    ok: bool
    degraded: bool
    active_track_id: str | None
    suggested_member_id: str | None
    confidence: float
    reason: str
    elapsed_ms: float
    candidates: tuple[CandidateScore, ...]
    grants_personal_memory: bool = GRANTS_PERSONAL_MEMORY
    grants_admin_or_l2: bool = GRANTS_ADMIN_OR_L2
    t1_hint_only: bool = T1_HINT_ONLY

    def __post_init__(self) -> None:
        # Enforce hard authorization ceiling even if constructed directly.
        if self.grants_personal_memory or self.grants_admin_or_l2 or not self.t1_hint_only:
            raise ValueError("ActiveSpeakerDecision is strictly T1-hint-only and cannot grant authority")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "degraded": self.degraded,
            "active_track_id": self.active_track_id,
            "suggested_member_id": self.suggested_member_id,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "candidates": [c.to_dict() for c in self.candidates],
            "authorization": {
                "t1_hint_only": T1_HINT_ONLY,
                "grants_personal_memory": GRANTS_PERSONAL_MEMORY,
                "grants_admin_or_l2": GRANTS_ADMIN_OR_L2,
            },
            "privacy": {
                "raw_media_persisted": False,
                "in_memory_only": True,
            },
        }


class ActiveSpeakerScorer(Protocol):
    """Backend protocol scoring `(mfcc_feature, visual_frames)` -> per-frame scores."""

    name: str

    def score_track(self, audio_mfcc: np.ndarray, visual_frames: np.ndarray) -> np.ndarray: ...


class ActiveSpeakerUnavailable(RuntimeError):
    """Raised when LR-ASD ONNX weights are missing, corrupted, or uninitialized."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def allows_t1_speaker_hint(decision: ActiveSpeakerDecision | None) -> bool:
    """True only when a live, unambiguous active speaker was resolved as a T1 hint."""
    return bool(
        decision is not None
        and decision.ok
        and not decision.degraded
        and decision.active_track_id is not None
        and T1_HINT_ONLY
    )


def grants_personal_memory_lock(_decision: ActiveSpeakerDecision | None = None) -> bool:
    return GRANTS_PERSONAL_MEMORY


def grants_admin_or_l2(_decision: ActiveSpeakerDecision | None = None) -> bool:
    return GRANTS_ADMIN_OR_L2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_model_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = env.get(MODEL_DIR_ENV, "").strip()
    return Path(override) if override else DEFAULT_MODEL_DIR


def verify_lrasd_model_dir(model_dir: Path | None = None) -> tuple[bool, dict[str, str], str]:
    """Verify all three MIT LR-ASD ONNX files exist and match pinned SHA-256 digests."""
    target = model_dir if model_dir is not None else default_model_dir()
    if not target.is_dir():
        return False, {}, f"model_dir_missing:{target.name}"

    digests: dict[str, str] = {}
    for filename, expected_sha in LRASD_MODEL_SHA256.items():
        path = target / filename
        if not path.is_file():
            return False, digests, f"model_missing:{filename}"
        actual = sha256_file(path)
        digests[filename] = actual
        if actual != expected_sha:
            return False, digests, f"model_sha256_mismatch:{filename}"
    return True, digests, "ok"


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    *,
    num_filters: int = 26,
    nfft: int = 512,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    low_freq: float = 0.0,
    high_freq: float | None = None,
) -> np.ndarray:
    hi = float(high_freq if high_freq is not None else sample_rate / 2.0)
    mel_points = np.linspace(_hz_to_mel(np.array(low_freq)), _hz_to_mel(np.array(hi)), num_filters + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((nfft + 1) * hz_points / sample_rate).astype(np.int64)
    fbank = np.zeros((num_filters, nfft // 2 + 1), dtype=np.float64)
    for m in range(num_filters):
        left, center, right = int(bins[m]), int(bins[m + 1]), int(bins[m + 2])
        if center > left:
            for k in range(left, center):
                if 0 <= k < fbank.shape[1]:
                    fbank[m, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, right):
                if 0 <= k < fbank.shape[1]:
                    fbank[m, k] = (right - k) / (right - center)
    return fbank


_DEFAULT_MEL_FBANK = _mel_filterbank()


def sanitize_audio_16k(audio: np.ndarray) -> np.ndarray:
    """Normalize input audio to 1-D finite float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.dtype == np.int16:
        out = arr.astype(np.float32) / 32768.0
    else:
        out = arr.astype(np.float32, copy=False)
        if np.max(np.abs(out)) > 2.0:
            # Handle float-cast PCM16 buffers gracefully.
            out = out / 32768.0
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def audio_rms(audio_16k: np.ndarray) -> float:
    clean = sanitize_audio_16k(audio_16k)
    if clean.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))


def extract_mfcc_13(
    audio_16k: np.ndarray,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    win_s: float = 0.025,
    step_s: float = 0.010,
    num_cep: int = MFCC_NUM_CEP,
    nfft: int = 512,
    preemph: float = 0.97,
    cep_lifter: float = 22.0,
) -> np.ndarray:
    """Pure NumPy/SciPy 13-dim MFCC matching LR-ASD's 100 fps audio frontend input.

    Returns float32 array of shape `(num_frames, 13)`.
    """
    clean = sanitize_audio_16k(audio_16k)
    if clean.size == 0:
        return np.zeros((0, num_cep), dtype=np.float32)

    # Scale to int16 dynamic range to match `python_speech_features.mfcc(pcm_int16)`.
    signal = clean.astype(np.float64) * 32768.0
    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    if signal.size > 1:
        emphasized[1:] = signal[1:] - preemph * signal[:-1]

    frame_len = max(1, int(round(win_s * sample_rate)))
    frame_step = max(1, int(round(step_s * sample_rate)))
    sig_len = emphasized.size
    if sig_len <= frame_len:
        num_frames = 1
    else:
        num_frames = 1 + int(math.ceil((sig_len - frame_len) / frame_step))

    pad_len = (num_frames - 1) * frame_step + frame_len
    if pad_len > sig_len:
        emphasized = np.pad(emphasized, (0, pad_len - sig_len), mode="constant")

    indices = (
        np.arange(frame_len, dtype=np.int64)[None, :]
        + (np.arange(num_frames, dtype=np.int64) * frame_step)[:, None]
    )
    frames = emphasized[indices]
    frame_energy = np.sum(frames * frames, axis=1)
    frame_energy = np.where(frame_energy <= 1e-12, 1e-12, frame_energy)

    spec = np.fft.rfft(frames, n=nfft, axis=1)
    pow_spec = (1.0 / nfft) * (np.abs(spec) ** 2)

    fbank = (
        _DEFAULT_MEL_FBANK
        if sample_rate == AUDIO_SAMPLE_RATE and nfft == 512
        else _mel_filterbank(nfft=nfft, sample_rate=sample_rate)
    )
    feat = np.dot(pow_spec, fbank.T)
    feat = np.where(feat <= 1e-12, 1e-12, feat)
    log_feat = np.log(feat)

    cep = dct(log_feat, type=2, axis=1, norm="ortho")[:, :num_cep]
    if cep_lifter > 0:
        n = np.arange(num_cep, dtype=np.float64)
        lift = 1.0 + (cep_lifter / 2.0) * np.sin(math.pi * n / cep_lifter)
        cep = cep * lift[None, :]
    cep[:, 0] = np.log(frame_energy)
    return np.nan_to_num(cep, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def prepare_mouth_crop(
    image: np.ndarray,
    face_box: Sequence[float] | None = None,
    *,
    target_size: int = VISUAL_TARGET_SIZE,
    crop_size: int = VISUAL_CROP_SIZE,
) -> np.ndarray | None:
    """Convert an in-memory face frame or full BGR frame + box to a 112x112 float32 gray crop."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = np.clip(image, 0, 255).astype(np.uint8)
    else:
        return None

    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return None

    roi = gray
    if face_box is not None:
        try:
            vals = np.asarray(face_box, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if vals.size < 4 or not np.isfinite(vals[:4]).all():
            return None
        x, y, bw, bh = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        if bw < 4.0 or bh < 4.0:
            return None
        x0 = max(0, int(math.floor(x)))
        y0 = max(0, int(math.floor(y)))
        x1 = min(w, int(math.ceil(x + bw)))
        y1 = min(h, int(math.ceil(y + bh)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        roi = gray[y0:y1, x0:x1]

    resized = cv2.resize(roi, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    margin = max(0, (target_size - crop_size) // 2)
    cropped = resized[margin : margin + crop_size, margin : margin + crop_size]
    if cropped.shape != (crop_size, crop_size):
        cropped = cv2.resize(cropped, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return cropped.astype(np.float32)


def _normalize_visual_stack(frames: Sequence[np.ndarray]) -> np.ndarray | None:
    """Stack and validate candidate frames into `(T, 112, 112)` float32."""
    normalized: list[np.ndarray] = []
    for frame in frames:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        if frame.ndim == 2 and frame.shape == (VISUAL_CROP_SIZE, VISUAL_CROP_SIZE):
            arr = np.nan_to_num(frame.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
            normalized.append(np.clip(arr, 0.0, 255.0))
        else:
            crop = prepare_mouth_crop(frame)
            if crop is not None:
                normalized.append(crop)
    if not normalized:
        return None
    return np.stack(normalized, axis=0).astype(np.float32, copy=False)


def align_audio_visual(
    audio_mfcc: np.ndarray, visual_frames: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align `(N_audio, 13)` MFCC and `(T_vis, 112, 112)` frames to `T*4` and `T`."""
    if audio_mfcc.ndim != 2 or audio_mfcc.shape[1] != MFCC_NUM_CEP:
        raise ValueError(f"expected MFCC shape (N, {MFCC_NUM_CEP}), got {audio_mfcc.shape}")
    if visual_frames.ndim != 3 or visual_frames.shape[1:] != (VISUAL_CROP_SIZE, VISUAL_CROP_SIZE):
        raise ValueError(
            f"expected visual shape (T, {VISUAL_CROP_SIZE}, {VISUAL_CROP_SIZE}), got {visual_frames.shape}"
        )
    max_t_audio = audio_mfcc.shape[0] // MFCC_FRAMES_PER_VIDEO_FRAME
    t_steps = min(int(visual_frames.shape[0]), int(max_t_audio))
    if t_steps < 1:
        return (
            np.zeros((0, MFCC_NUM_CEP), dtype=np.float32),
            np.zeros((0, VISUAL_CROP_SIZE, VISUAL_CROP_SIZE), dtype=np.float32),
            0,
        )
    return (
        audio_mfcc[: t_steps * MFCC_FRAMES_PER_VIDEO_FRAME].astype(np.float32, copy=False),
        visual_frames[:t_steps].astype(np.float32, copy=False),
        t_steps,
    )


class CallableActiveSpeakerScorer:
    """Deterministic adapter wrapping `fn(audio_mfcc, visual_frames) -> scores`."""

    def __init__(
        self,
        fn: Callable[[np.ndarray, np.ndarray], np.ndarray | Sequence[float] | float],
        *,
        name: str = "callable_asd",
    ) -> None:
        self._fn = fn
        self.name = name

    def score_track(self, audio_mfcc: np.ndarray, visual_frames: np.ndarray) -> np.ndarray:
        raw = self._fn(audio_mfcc, visual_frames)
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"scorer {self.name!r} returned empty or non-finite scores")
        return arr


class LrAsdOnnxScorer:
    """CPU-only `onnxruntime` runner for the three MIT LR-ASD ONNX models."""

    name = "lrasd_onnx_cpu"

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        intra_op_threads: int = 2,
    ) -> None:
        self.model_dir = model_dir if model_dir is not None else default_model_dir()
        ok, digests, reason = verify_lrasd_model_dir(self.model_dir)
        if not ok:
            raise ActiveSpeakerUnavailable(reason)
        self.model_digests = digests

        try:
            import onnxruntime as ort
        except Exception as exc:
            raise ActiveSpeakerUnavailable(f"onnxruntime_import_error:{type(exc).__name__}") from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        try:
            self._sess_audio = ort.InferenceSession(
                str(self.model_dir / "audio_frontend.onnx"),
                sess_options=opts,
                providers=providers,
            )
            self._sess_visual = ort.InferenceSession(
                str(self.model_dir / "visual_frontend.onnx"),
                sess_options=opts,
                providers=providers,
            )
            self._sess_backend = ort.InferenceSession(
                str(self.model_dir / "av_backend.onnx"),
                sess_options=opts,
                providers=providers,
            )
        except Exception as exc:
            raise ActiveSpeakerUnavailable(f"onnx_session_load_failed:{type(exc).__name__}") from exc

        self._lock = Lock()
        self._latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)

    def latency_snapshot(self) -> LatencySnapshot:
        with self._lock:
            vals = list(self._latencies_ms)
        if not vals:
            return LatencySnapshot(0, None, None)
        ordered = sorted(vals)
        p50 = float(statistics.median(ordered))
        idx95 = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
        return LatencySnapshot(len(ordered), round(p50, 2), round(float(ordered[idx95]), 2))

    def score_track(self, audio_mfcc: np.ndarray, visual_frames: np.ndarray) -> np.ndarray:
        aligned_a, aligned_v, t_steps = align_audio_visual(audio_mfcc, visual_frames)
        if t_steps < 1:
            raise ValueError("insufficient aligned frames for LR-ASD inference")

        audio_input = aligned_a[np.newaxis, ...]  # (1, T*4, 13)
        visual_input = aligned_v[np.newaxis, ...]  # (1, T, 112, 112)

        t0 = time.perf_counter()
        with self._lock:
            audio_embed = self._sess_audio.run(None, {"audio_feature": audio_input})[0]
            visual_embed = self._sess_visual.run(None, {"visual_feature": visual_input})[0]
            raw_scores = self._sess_backend.run(
                None,
                {"audio_embed": audio_embed, "visual_embed": visual_embed},
            )[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(elapsed_ms)

        scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        if scores.size == 0 or not np.isfinite(scores).all():
            raise ValueError("LR-ASD ONNX returned empty or non-finite scores")
        return scores


def _fuse_voiceprint(
    asd_score: float,
    *,
    voiceprint_similarity: float | None,
    voiceprint_conflict: bool,
    active_threshold: float,
) -> float:
    """Conservatively fuse LR-ASD visual-audio score with optional sherpa-onnx voiceprint."""
    if not math.isfinite(asd_score):
        return -10.0
    if voiceprint_conflict:
        # Penalize strongly when voiceprint contradicts the visual candidate.
        if asd_score > 0.0:
            return asd_score * 0.45 - 0.35
        return asd_score - 0.35
    if voiceprint_similarity is None or not math.isfinite(voiceprint_similarity):
        return asd_score
    sim = min(max(float(voiceprint_similarity), 0.0), 1.0)
    if asd_score < active_threshold * 0.5:
        # Voiceprint alone must never promote a silent / closed-mouth face to active.
        return asd_score
    if sim >= 0.72:
        return max(asd_score, asd_score * 0.75 + sim * 0.50)
    return asd_score * 0.85 + sim * 0.15


def _score_to_confidence(score: float) -> float:
    """Map raw LR-ASD score to a bounded [0, 1] display confidence."""
    clamped = min(max(float(score), -12.0), 12.0)
    return float(1.0 / (1.0 + math.exp(-clamped)))


class LivingRoomSpeakerResolver:
    """Resolves the active speaker among living-room face tracks as a T1-only hint."""

    def __init__(
        self,
        *,
        scorer: ActiveSpeakerScorer | None = None,
        model_dir: Path | None = None,
        active_threshold: float = 0.0,
        ambiguity_margin: float = 0.25,
        min_audio_rms: float = 0.005,
        min_frames: int = 2,
    ) -> None:
        self._scorer: ActiveSpeakerScorer | None = scorer
        self._unavailable_reason: str | None = None
        if self._scorer is None:
            try:
                self._scorer = LrAsdOnnxScorer(model_dir=model_dir)
            except ActiveSpeakerUnavailable as exc:
                self._unavailable_reason = exc.reason

        self.active_threshold = float(active_threshold)
        self.ambiguity_margin = max(0.0, float(ambiguity_margin))
        self.min_audio_rms = max(0.0, float(min_audio_rms))
        self.min_frames = max(1, int(min_frames))

    @property
    def ready(self) -> bool:
        return self._scorer is not None

    def status(self) -> dict[str, Any]:
        snap = (
            self._scorer.latency_snapshot()
            if isinstance(self._scorer, LrAsdOnnxScorer)
            else LatencySnapshot(0, None, None)
        )
        return {
            "ready": self.ready,
            "backend": self._scorer.name if self._scorer is not None else "unavailable",
            "unavailable_reason": self._unavailable_reason,
            "t1_hint_only": T1_HINT_ONLY,
            "grants_personal_memory": GRANTS_PERSONAL_MEMORY,
            "grants_admin_or_l2": GRANTS_ADMIN_OR_L2,
            "latency_ms": {
                "samples": snap.samples,
                "p50": snap.p50_ms,
                "p95": snap.p95_ms,
            },
        }

    def resolve(
        self,
        audio_16k: np.ndarray,
        candidates: Sequence[FaceTrackCandidate],
    ) -> ActiveSpeakerDecision:
        """Score all live candidates in memory and return a T1-only speaker hint."""
        t0 = time.perf_counter()

        def _done(
            *,
            ok: bool,
            degraded: bool,
            active_track_id: str | None,
            suggested_member_id: str | None,
            confidence: float,
            reason: str,
            scored: Sequence[CandidateScore],
        ) -> ActiveSpeakerDecision:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ActiveSpeakerDecision(
                ok=ok,
                degraded=degraded,
                active_track_id=active_track_id,
                suggested_member_id=suggested_member_id,
                confidence=confidence,
                reason=reason,
                elapsed_ms=elapsed,
                candidates=tuple(scored),
            )

        if self._scorer is None:
            return _done(
                ok=False,
                degraded=True,
                active_track_id=None,
                suggested_member_id=None,
                confidence=0.0,
                reason=self._unavailable_reason or "scorer_unavailable",
                scored=(),
            )

        if not candidates:
            return _done(
                ok=True,
                degraded=False,
                active_track_id=None,
                suggested_member_id=None,
                confidence=0.0,
                reason="no_candidates",
                scored=(),
            )

        rms = audio_rms(audio_16k)
        if rms < self.min_audio_rms:
            return _done(
                ok=True,
                degraded=False,
                active_track_id=None,
                suggested_member_id=None,
                confidence=0.0,
                reason="audio_silent",
                scored=[
                    CandidateScore(
                        track_id=c.track_id,
                        member_id=c.member_id,
                        liveness_passed=c.liveness_passed,
                        asd_score=None,
                        fused_score=None,
                        frames_used=0,
                        rejected_reason="audio_silent" if c.liveness_passed else "liveness_failed",
                    )
                    for c in candidates
                ],
            )

        mfcc = extract_mfcc_13(audio_16k)
        scored_rows: list[CandidateScore] = []
        eligible: list[CandidateScore] = []

        for cand in candidates:
            if not cand.liveness_passed:
                scored_rows.append(
                    CandidateScore(
                        track_id=cand.track_id,
                        member_id=cand.member_id,
                        liveness_passed=False,
                        asd_score=None,
                        fused_score=None,
                        frames_used=0,
                        rejected_reason="liveness_failed",
                    )
                )
                continue

            vis = _normalize_visual_stack(cand.frames)
            if vis is None:
                scored_rows.append(
                    CandidateScore(
                        track_id=cand.track_id,
                        member_id=cand.member_id,
                        liveness_passed=True,
                        asd_score=None,
                        fused_score=None,
                        frames_used=0,
                        rejected_reason="invalid_visual_frames",
                    )
                )
                continue

            aligned_a, aligned_v, t_steps = align_audio_visual(mfcc, vis)
            if t_steps < self.min_frames:
                scored_rows.append(
                    CandidateScore(
                        track_id=cand.track_id,
                        member_id=cand.member_id,
                        liveness_passed=True,
                        asd_score=None,
                        fused_score=None,
                        frames_used=t_steps,
                        rejected_reason=f"insufficient_frames:{t_steps}<{self.min_frames}",
                    )
                )
                continue

            try:
                per_frame = self._scorer.score_track(aligned_a, aligned_v)
                asd_val = float(np.mean(per_frame, dtype=np.float64))
                if not math.isfinite(asd_val):
                    raise ValueError("non_finite_asd_score")
            except Exception as exc:
                return _done(
                    ok=False,
                    degraded=True,
                    active_track_id=None,
                    suggested_member_id=None,
                    confidence=0.0,
                    reason=f"inference_error:{type(exc).__name__}",
                    scored=scored_rows,
                )

            fused_val = _fuse_voiceprint(
                asd_val,
                voiceprint_similarity=cand.voiceprint_similarity,
                voiceprint_conflict=cand.voiceprint_conflict,
                active_threshold=self.active_threshold,
            )
            row = CandidateScore(
                track_id=cand.track_id,
                member_id=cand.member_id,
                liveness_passed=True,
                asd_score=asd_val,
                fused_score=fused_val,
                frames_used=t_steps,
            )
            scored_rows.append(row)
            eligible.append(row)

            # Release per-candidate buffers immediately.
            del vis, aligned_a, aligned_v

        del mfcc

        if not eligible:
            reason = (
                "all_candidates_failed_liveness"
                if all(not c.liveness_passed for c in candidates)
                else "no_eligible_candidates"
            )
            return _done(
                ok=True,
                degraded=False,
                active_track_id=None,
                suggested_member_id=None,
                confidence=0.0,
                reason=reason,
                scored=scored_rows,
            )

        ranked = sorted(
            eligible,
            key=lambda item: float(item.fused_score if item.fused_score is not None else -1e9),
            reverse=True,
        )
        top = ranked[0]
        assert top.fused_score is not None

        if top.fused_score < self.active_threshold:
            return _done(
                ok=True,
                degraded=False,
                active_track_id=None,
                suggested_member_id=None,
                confidence=_score_to_confidence(top.fused_score),
                reason="no_active_speaker_above_threshold",
                scored=scored_rows,
            )

        if len(ranked) >= 2:
            second = ranked[1]
            assert second.fused_score is not None
            if (top.fused_score - second.fused_score) < self.ambiguity_margin:
                return _done(
                    ok=True,
                    degraded=False,
                    active_track_id=None,
                    suggested_member_id=None,
                    confidence=_score_to_confidence(top.fused_score),
                    reason="ambiguous_multi_speaker",
                    scored=scored_rows,
                )

        return _done(
            ok=True,
            degraded=False,
            active_track_id=top.track_id,
            suggested_member_id=top.member_id,
            confidence=_score_to_confidence(top.fused_score),
            reason="active_speaker_resolved",
            scored=scored_rows,
        )


__all__ = [
    "AUDIO_SAMPLE_RATE",
    "ActiveSpeakerDecision",
    "ActiveSpeakerScorer",
    "ActiveSpeakerUnavailable",
    "CallableActiveSpeakerScorer",
    "CandidateScore",
    "DEFAULT_MODEL_DIR",
    "FaceTrackCandidate",
    "GRANTS_ADMIN_OR_L2",
    "GRANTS_PERSONAL_MEMORY",
    "LRASD_MODEL_SHA256",
    "LatencySnapshot",
    "LivingRoomSpeakerResolver",
    "LrAsdOnnxScorer",
    "MFCC_FRAMES_PER_VIDEO_FRAME",
    "MFCC_NUM_CEP",
    "MODEL_DIR_ENV",
    "T1_HINT_ONLY",
    "VIDEO_FPS",
    "VISUAL_CROP_SIZE",
    "VISUAL_TARGET_SIZE",
    "align_audio_visual",
    "allows_t1_speaker_hint",
    "audio_rms",
    "default_model_dir",
    "extract_mfcc_13",
    "grants_admin_or_l2",
    "grants_personal_memory_lock",
    "prepare_mouth_crop",
    "sanitize_audio_16k",
    "sha256_file",
    "verify_lrasd_model_dir",
]
