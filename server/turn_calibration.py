"""Privacy-preserving, in-memory household pause calibration for Smart Turn (3E).

Evaluates labelled temporary audio clips (`complete` vs `incomplete` mid-thought
pauses) grouped by speaker profile (`child_relaxed`, `standard`, `elder_slow`)
and sweeps `(complete_threshold, max_wait_ms)` to compute:
- `false_interrupt_rate` (fraction of `incomplete` pauses cut short)
- `complete_recall` (fraction of `complete` pauses ended promptly at `min_silence_ms`)
- `p50_extra_wait_ms` / `p95_extra_wait_ms` tail latency on `complete` turns

Hard admission gate:
- `recommend_enable=True` is emitted ONLY when sample counts meet the minimum
  floor, `false_interrupt_rate < 0.05`, `p95_extra_wait_ms` stays within the
  profile's latency budget, and `complete_recall` meets the minimum floor.
- Otherwise `recommend_enable=False` is forced (keeping VAD-only fallback) with
  explicit failure reasons.

Privacy invariants:
- Raw audio is decoded strictly in memory, scored once, and released before
  grid evaluation.
- No raw audio bytes, waveforms, or household file paths are copied, cached,
  or written to any output report.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
import uuid
import wave
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .asr import decode_audio_to_16k_float32, encode_float32_to_wav_bytes
from .turn_detector import (
    DEFAULT_MODEL_PATH,
    PROFILES,
    SAMPLE_RATE,
    SMART_TURN_V32_SHA256,
    SmartTurnOnnxDetector,
    TurnModelUnavailable,
    TurnProbabilityModel,
    sanitize_frame,
    sha256_file,
)

PauseLabel = Literal["complete", "incomplete"]
ProfileName = Literal["child_relaxed", "standard", "elder_slow"]

VALID_LABELS: frozenset[str] = frozenset({"complete", "incomplete"})
VALID_PROFILES: tuple[str, ...] = ("child_relaxed", "standard", "elder_slow")

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (
    0.35,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
)

DEFAULT_MAX_WAIT_GRID_MS: dict[str, tuple[int, ...]] = {
    "standard": (1000, 1200, 1500, 1800),
    "child_relaxed": (1800, 2200, 2500, 3000),
    "elder_slow": (2200, 2600, 3000, 3500),
}

DEFAULT_P95_EXTRA_WAIT_BUDGET_MS: dict[str, float] = {
    "standard": 1200.0,
    "child_relaxed": 2000.0,
    "elder_slow": 2400.0,
}

MAX_ALLOWED_FALSE_INTERRUPT_RATE: float = 0.05


class CalibrationInputError(ValueError):
    """Raised when calibration inputs or manifests are malformed."""


@dataclass(frozen=True)
class CalibrationSample:
    """One in-memory labelled pause clip. Never serialized to disk."""

    sample_id: str
    profile: str
    label: PauseLabel
    audio: np.ndarray = field(repr=False)
    pause_ms: float | None = None

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise CalibrationInputError(
                f"unknown profile {self.profile!r}; expected one of {sorted(PROFILES)}"
            )
        if self.label not in VALID_LABELS:
            raise CalibrationInputError(
                f"unknown label {self.label!r}; expected 'complete' or 'incomplete'"
            )
        if self.pause_ms is not None and (not math.isfinite(self.pause_ms) or self.pause_ms < 0.0):
            raise CalibrationInputError(f"pause_ms must be non-negative and finite, got {self.pause_ms}")


@dataclass(frozen=True)
class ScoredSample:
    """Anonymized scalar score retained after raw audio is released from memory."""

    profile: str
    label: PauseLabel
    probability: float
    infer_ms: float
    pause_ms: float | None = None


@dataclass(frozen=True)
class AdmissionGateConfig:
    """Hard admission criteria required before recommending Smart Turn activation."""

    min_complete_samples: int = 20
    min_incomplete_samples: int = 20
    max_false_interrupt_rate: float = MAX_ALLOWED_FALSE_INTERRUPT_RATE
    min_complete_recall: float = 0.80
    p95_extra_wait_budget_ms: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_P95_EXTRA_WAIT_BUDGET_MS)
    )

    def __post_init__(self) -> None:
        if self.min_complete_samples < 1 or self.min_incomplete_samples < 1:
            raise ValueError("minimum sample counts must be >= 1")
        if not 0.0 < self.max_false_interrupt_rate <= 1.0:
            raise ValueError("max_false_interrupt_rate must be in (0, 1]")
        if not 0.0 <= self.min_complete_recall <= 1.0:
            raise ValueError("min_complete_recall must be in [0, 1]")

    def budget_for(self, profile: str) -> float:
        return float(
            self.p95_extra_wait_budget_ms.get(
                profile, DEFAULT_P95_EXTRA_WAIT_BUDGET_MS.get(profile, 1500.0)
            )
        )


@dataclass(frozen=True)
class GridPointMetrics:
    """Aggregate metrics for a single `(complete_threshold, max_wait_ms)` point."""

    complete_threshold: float
    max_wait_ms: int
    min_silence_ms: int
    complete_count: int
    incomplete_count: int
    false_interrupts: int
    false_interrupt_rate: float
    complete_recalled: int
    complete_recall: float
    p50_extra_wait_ms: float
    p95_extra_wait_ms: float
    passes_gate: bool
    gate_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete_threshold": self.complete_threshold,
            "max_wait_ms": self.max_wait_ms,
            "min_silence_ms": self.min_silence_ms,
            "complete_count": self.complete_count,
            "incomplete_count": self.incomplete_count,
            "false_interrupts": self.false_interrupts,
            "false_interrupt_rate": round(self.false_interrupt_rate, 6),
            "complete_recalled": self.complete_recalled,
            "complete_recall": round(self.complete_recall, 6),
            "p50_extra_wait_ms": round(self.p50_extra_wait_ms, 2),
            "p95_extra_wait_ms": round(self.p95_extra_wait_ms, 2),
            "passes_gate": self.passes_gate,
            "gate_failures": list(self.gate_failures),
        }


@dataclass(frozen=True)
class ProfileCalibrationReport:
    """Per-profile calibration outcome and admission decision."""

    profile: str
    complete_count: int
    incomplete_count: int
    total_count: int
    recommend_enable: bool
    recommended_params: dict[str, Any] | None
    failure_reasons: tuple[str, ...]
    best_candidate: GridPointMetrics | None
    grid: tuple[GridPointMetrics, ...]
    p95_budget_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "complete_count": self.complete_count,
            "incomplete_count": self.incomplete_count,
            "total_count": self.total_count,
            "recommend_enable": self.recommend_enable,
            "recommended_params": dict(self.recommended_params) if self.recommended_params else None,
            "failure_reasons": list(self.failure_reasons),
            "p95_budget_ms": self.p95_budget_ms,
            "best_candidate": self.best_candidate.to_dict() if self.best_candidate else None,
            "grid": [pt.to_dict() for pt in self.grid],
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Top-level aggregate calibration report. Contains zero raw audio or paths."""

    recommend_enable: bool
    fallback_mode: str
    failure_reasons: tuple[str, ...]
    profiles: dict[str, ProfileCalibrationReport]
    model_info: dict[str, Any]
    gate_config: dict[str, Any]
    privacy: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommend_enable": self.recommend_enable,
            "fallback_mode": self.fallback_mode,
            "failure_reasons": list(self.failure_reasons),
            "profiles": {name: rep.to_dict() for name, rep in self.profiles.items()},
            "model_info": dict(self.model_info),
            "gate_config": dict(self.gate_config),
            "privacy": dict(self.privacy),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class CallableScorer:
    """Adapter wrapping a pure scoring function `fn(audio) -> float` as `TurnProbabilityModel`."""

    def __init__(self, fn: Callable[[np.ndarray], float], *, name: str = "callable") -> None:
        self._fn = fn
        self.name = name

    def predict_probability(self, audio: np.ndarray) -> float:
        value = float(self._fn(sanitize_frame(audio)))
        if not math.isfinite(value):
            raise ValueError(f"scorer {self.name!r} returned non-finite probability: {value}")
        return min(max(value, 0.0), 1.0)


def heuristic_energy_scorer(audio: np.ndarray) -> float:
    """Pure-function fallback scorer for weight-free dry-runs and tests.

    Compares trailing 300 ms RMS against overall clip RMS: a sharp energy drop
    at the tail produces a higher completion score than sustained mid-phrase energy.
    NOT intended for production calibration decisions.
    """
    clean = sanitize_frame(audio)
    if clean.size == 0:
        return 0.5
    tail_n = min(clean.size, int(0.3 * SAMPLE_RATE))
    overall_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))) + 1e-6
    tail_rms = float(np.sqrt(np.mean(clean[-tail_n:].astype(np.float64) ** 2)))
    ratio = tail_rms / overall_rms
    score = 1.0 / (1.0 + math.exp(4.0 * (ratio - 0.45)))
    return min(max(score, 0.0), 1.0)


def _resample_to_16k(samples: np.ndarray, src_rate: int) -> np.ndarray:
    if src_rate == SAMPLE_RATE:
        return samples.astype(np.float32, copy=False)
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(src_rate, SAMPLE_RATE)
        return resample_poly(samples, SAMPLE_RATE // g, src_rate // g).astype(np.float32)
    except ImportError:
        dst_len = max(1, int(round(samples.size * SAMPLE_RATE / src_rate)))
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)


def decode_wav_bytes_in_memory(raw_bytes: bytes) -> np.ndarray:
    """Decode 16-bit PCM WAV bytes directly in memory into 16 kHz mono float32."""
    with wave.open(io.BytesIO(raw_bytes), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise CalibrationInputError(f"expected 16-bit PCM WAV, got {8 * width}-bit")
    if channels < 1:
        raise CalibrationInputError("WAV has zero channels")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return sanitize_frame(_resample_to_16k(samples, rate))


def load_wav_in_memory(path: Path) -> np.ndarray:
    """Read a temporary WAV file into memory without copying or persisting it."""
    if not path.is_file():
        raise CalibrationInputError(f"audio file not found: {path.name}")
    return decode_wav_bytes_in_memory(path.read_bytes())


def iter_samples_from_directory(root: Path) -> Iterable[CalibrationSample]:
    """Yield in-memory samples from `<root>/<profile>/<label>/*.wav`."""
    if not root.is_dir():
        raise CalibrationInputError("calibration input directory does not exist")
    counter = 0
    for profile in VALID_PROFILES:
        for label in ("complete", "incomplete"):
            subdir = root / profile / label
            if not subdir.is_dir():
                continue
            for wav_path in sorted(subdir.glob("*.wav")):
                counter += 1
                audio = load_wav_in_memory(wav_path)
                yield CalibrationSample(
                    sample_id=f"s_{counter:05d}",
                    profile=profile,
                    label=label,  # type: ignore[arg-type]
                    audio=audio,
                )


def iter_samples_from_manifest(manifest_path: Path) -> Iterable[CalibrationSample]:
    """Yield in-memory samples described by a JSON array or JSONL manifest.

    Each entry expects:
    - `path`: relative (to manifest parent) or absolute path to a temporary WAV file
    - `profile`: `child_relaxed` | `standard` | `elder_slow`
    - `label`: `complete` | `incomplete`
    - `pause_ms` (optional): observed thinking pause length in milliseconds
    """
    if not manifest_path.is_file():
        raise CalibrationInputError("manifest file does not exist")
    raw_text = manifest_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return
    if raw_text.startswith("["):
        entries = json.loads(raw_text)
        if not isinstance(entries, list):
            raise CalibrationInputError("JSON manifest must be a list of sample objects")
    else:
        entries = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    base_dir = manifest_path.parent
    for idx, item in enumerate(entries, start=1):
        if not isinstance(item, Mapping):
            raise CalibrationInputError(f"manifest entry #{idx} must be a JSON object")
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            raise CalibrationInputError(f"manifest entry #{idx} missing 'path'")
        wav_path = Path(raw_path)
        if not wav_path.is_absolute():
            wav_path = base_dir / wav_path
        profile = str(item.get("profile") or "").strip()
        label = str(item.get("label") or "").strip()
        pause_raw = item.get("pause_ms")
        pause_ms = float(pause_raw) if pause_raw is not None else None
        audio = load_wav_in_memory(wav_path)
        yield CalibrationSample(
            sample_id=f"m_{idx:05d}",
            profile=profile,
            label=label,  # type: ignore[arg-type]
            audio=audio,
            pause_ms=pause_ms,
        )


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile on a non-empty float sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return float(ordered[idx])


def _evaluate_grid_point(
    *,
    profile: str,
    scored: Sequence[ScoredSample],
    complete_threshold: float,
    max_wait_ms: int,
    gate: AdmissionGateConfig,
) -> GridPointMetrics:
    min_silence_ms = PROFILES[profile].min_silence_ms
    complete_items = [s for s in scored if s.label == "complete"]
    incomplete_items = [s for s in scored if s.label == "incomplete"]

    complete_count = len(complete_items)
    incomplete_count = len(incomplete_items)

    false_interrupts = 0
    for item in incomplete_items:
        cut_by_model = item.probability >= complete_threshold
        cut_by_timeout = item.pause_ms is not None and item.pause_ms > float(max_wait_ms)
        if cut_by_model or cut_by_timeout:
            false_interrupts += 1

    false_interrupt_rate = (
        false_interrupts / incomplete_count if incomplete_count > 0 else 1.0
    )

    complete_recalled = 0
    extra_waits: list[float] = []
    fallback_wait = float(max(0, max_wait_ms - min_silence_ms))
    for item in complete_items:
        if item.probability >= complete_threshold:
            complete_recalled += 1
            extra_waits.append(0.0)
        else:
            extra_waits.append(fallback_wait)

    complete_recall = complete_recalled / complete_count if complete_count > 0 else 0.0
    p50_wait = percentile(extra_waits, 50.0)
    p95_wait = percentile(extra_waits, 95.0)

    failures: list[str] = []
    if complete_count < gate.min_complete_samples:
        failures.append(
            f"insufficient_complete_samples:{complete_count}<{gate.min_complete_samples}"
        )
    if incomplete_count < gate.min_incomplete_samples:
        failures.append(
            f"insufficient_incomplete_samples:{incomplete_count}<{gate.min_incomplete_samples}"
        )
    if not (false_interrupt_rate < gate.max_false_interrupt_rate):
        failures.append(
            f"false_interrupt_rate_exceeds_limit:{false_interrupt_rate:.4f}>={gate.max_false_interrupt_rate:.4f}"
        )
    budget_ms = gate.budget_for(profile)
    if p95_wait > budget_ms:
        failures.append(f"p95_extra_wait_exceeds_budget:{p95_wait:.1f}>{budget_ms:.1f}")
    if complete_recall < gate.min_complete_recall:
        failures.append(
            f"complete_recall_below_minimum:{complete_recall:.4f}<{gate.min_complete_recall:.4f}"
        )

    return GridPointMetrics(
        complete_threshold=round(float(complete_threshold), 4),
        max_wait_ms=int(max_wait_ms),
        min_silence_ms=min_silence_ms,
        complete_count=complete_count,
        incomplete_count=incomplete_count,
        false_interrupts=false_interrupts,
        false_interrupt_rate=false_interrupt_rate,
        complete_recalled=complete_recalled,
        complete_recall=complete_recall,
        p50_extra_wait_ms=p50_wait,
        p95_extra_wait_ms=p95_wait,
        passes_gate=not failures,
        gate_failures=tuple(failures),
    )


def _rank_key(pt: GridPointMetrics) -> tuple[float, float, float, float]:
    return (
        pt.false_interrupt_rate,
        pt.p95_extra_wait_ms,
        -pt.complete_recall,
        pt.p50_extra_wait_ms,
    )


def calibrate_profile(
    profile: str,
    scored_samples: Sequence[ScoredSample],
    *,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    max_wait_grid_ms: Sequence[int] | None = None,
    gate: AdmissionGateConfig | None = None,
) -> ProfileCalibrationReport:
    """Sweep `(complete_threshold, max_wait_ms)` for one profile and apply the hard gate."""
    if profile not in PROFILES:
        raise CalibrationInputError(f"unknown profile: {profile!r}")
    cfg = gate or AdmissionGateConfig()
    min_silence_ms = PROFILES[profile].min_silence_ms
    waits = tuple(
        int(w)
        for w in (max_wait_grid_ms if max_wait_grid_ms is not None else DEFAULT_MAX_WAIT_GRID_MS[profile])
        if int(w) >= min_silence_ms
    )
    thresholds = tuple(float(t) for t in threshold_grid if 0.0 < float(t) < 1.0)
    if not thresholds or not waits:
        raise CalibrationInputError(f"empty calibration grid for profile {profile!r}")

    complete_count = sum(1 for s in scored_samples if s.label == "complete")
    incomplete_count = sum(1 for s in scored_samples if s.label == "incomplete")

    grid_points: list[GridPointMetrics] = []
    for thr in thresholds:
        for mw in waits:
            grid_points.append(
                _evaluate_grid_point(
                    profile=profile,
                    scored=scored_samples,
                    complete_threshold=thr,
                    max_wait_ms=mw,
                    gate=cfg,
                )
            )

    passing = [pt for pt in grid_points if pt.passes_gate]
    if passing:
        best = min(passing, key=_rank_key)
        return ProfileCalibrationReport(
            profile=profile,
            complete_count=complete_count,
            incomplete_count=incomplete_count,
            total_count=complete_count + incomplete_count,
            recommend_enable=True,
            recommended_params={
                "profile": profile,
                "min_silence_ms": min_silence_ms,
                "complete_threshold": best.complete_threshold,
                "max_wait_ms": best.max_wait_ms,
            },
            failure_reasons=(),
            best_candidate=best,
            grid=tuple(grid_points),
            p95_budget_ms=cfg.budget_for(profile),
        )

    best_attempt = min(grid_points, key=_rank_key)
    reasons: list[str] = []
    if complete_count < cfg.min_complete_samples:
        reasons.append(
            f"insufficient_complete_samples:{complete_count}<{cfg.min_complete_samples}"
        )
    if incomplete_count < cfg.min_incomplete_samples:
        reasons.append(
            f"insufficient_incomplete_samples:{incomplete_count}<{cfg.min_incomplete_samples}"
        )
    for item in best_attempt.gate_failures:
        if item not in reasons:
            reasons.append(item)
    if "no_passing_grid_candidate" not in reasons:
        reasons.append("no_passing_grid_candidate")

    return ProfileCalibrationReport(
        profile=profile,
        complete_count=complete_count,
        incomplete_count=incomplete_count,
        total_count=complete_count + incomplete_count,
        recommend_enable=False,
        recommended_params=None,
        failure_reasons=tuple(reasons),
        best_candidate=best_attempt,
        grid=tuple(grid_points),
        p95_budget_ms=cfg.budget_for(profile),
    )


def resolve_calibrator_detector(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    scorer: TurnProbabilityModel | Callable[[np.ndarray], float] | None = None,
    allow_energy_fallback: bool = False,
) -> tuple[TurnProbabilityModel, dict[str, Any]]:
    """Build the detector for calibration: explicit scorer, real ONNX, or energy fallback."""
    if scorer is not None:
        if hasattr(scorer, "predict_probability"):
            return scorer, {  # type: ignore[return-value]
                "backend": getattr(scorer, "name", type(scorer).__name__),
                "weights_loaded": isinstance(scorer, SmartTurnOnnxDetector),
            }
        wrapped = CallableScorer(scorer)  # type: ignore[arg-type]
        return wrapped, {"backend": wrapped.name, "weights_loaded": False}

    try:
        detector = SmartTurnOnnxDetector(model_path)
        return detector, {
            "backend": "smart_turn_onnx",
            "weights_loaded": True,
            "model_sha256": sha256_file(model_path),
            "expected_sha256": SMART_TURN_V32_SHA256,
        }
    except TurnModelUnavailable as exc:
        if allow_energy_fallback:
            return CallableScorer(heuristic_energy_scorer, name="heuristic_energy_fallback"), {
                "backend": "heuristic_energy_fallback",
                "weights_loaded": False,
                "onnx_unavailable_reason": exc.reason,
            }
        raise


def run_calibration(
    samples: Iterable[CalibrationSample],
    *,
    detector: TurnProbabilityModel | Callable[[np.ndarray], float],
    model_info: Mapping[str, Any] | None = None,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    max_wait_grids_ms: Mapping[str, Sequence[int]] | None = None,
    gate: AdmissionGateConfig | None = None,
    required_profiles: Sequence[str] | None = None,
) -> CalibrationReport:
    """Score clips strictly in memory, discard audio immediately, and evaluate the grid."""
    cfg = gate or AdmissionGateConfig()
    model: TurnProbabilityModel = (
        detector if hasattr(detector, "predict_probability") else CallableScorer(detector)  # type: ignore[arg-type]
    )

    by_profile: dict[str, list[ScoredSample]] = {}
    infer_latencies_ms: list[float] = []

    for sample in samples:
        t0 = time.perf_counter()
        prob = float(model.predict_probability(sample.audio))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        if not math.isfinite(prob):
            raise CalibrationInputError(f"detector returned non-finite probability for {sample.sample_id}")
        prob = min(max(prob, 0.0), 1.0)
        infer_latencies_ms.append(infer_ms)
        by_profile.setdefault(sample.profile, []).append(
            ScoredSample(
                profile=sample.profile,
                label=sample.label,
                probability=prob,
                infer_ms=infer_ms,
                pause_ms=sample.pause_ms,
            )
        )
        # Drop strong reference to the audio buffer immediately after scoring.
        del sample

    target_profiles = (
        list(required_profiles)
        if required_profiles is not None
        else sorted(by_profile.keys())
    )

    profile_reports: dict[str, ProfileCalibrationReport] = {}
    top_failures: list[str] = []

    if not target_profiles:
        top_failures.append("no_samples")
    else:
        for prof in target_profiles:
            wait_grid = max_wait_grids_ms.get(prof) if max_wait_grids_ms else None
            rep = calibrate_profile(
                prof,
                by_profile.get(prof, ()),
                threshold_grid=threshold_grid,
                max_wait_grid_ms=wait_grid,
                gate=cfg,
            )
            profile_reports[prof] = rep
            if not rep.recommend_enable:
                top_failures.append(f"{prof}:failed_gate")

    recommend_enable = bool(profile_reports) and all(
        rep.recommend_enable for rep in profile_reports.values()
    )

    info = dict(model_info or {"backend": getattr(model, "name", type(model).__name__)})
    info["infer_latency_ms"] = {
        "p50": round(percentile(infer_latencies_ms, 50.0), 2),
        "p95": round(percentile(infer_latencies_ms, 95.0), 2),
        "samples": len(infer_latencies_ms),
    }

    return CalibrationReport(
        recommend_enable=recommend_enable,
        fallback_mode="vad",
        failure_reasons=tuple(top_failures),
        profiles=profile_reports,
        model_info=info,
        gate_config={
            "min_complete_samples": cfg.min_complete_samples,
            "min_incomplete_samples": cfg.min_incomplete_samples,
            "max_false_interrupt_rate": cfg.max_false_interrupt_rate,
            "min_complete_recall": cfg.min_complete_recall,
            "p95_extra_wait_budget_ms": {
                k: float(v) for k, v in cfg.p95_extra_wait_budget_ms.items()
            },
        },
        privacy={
            "raw_audio_persisted": False,
            "in_memory_only": True,
            "paths_redacted": True,
        },
    )


DEFAULT_DATASET_DIR = Path(
    os.environ.get(
        "XIAOSHU_SMART_TURN_DATASET_DIR",
        "/4TNVMe3/xiaoshu-companion-runtime/datasets/smart_turn",
    )
)
DEFAULT_THRESHOLDS = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))  # 0.30 .. 0.95


def save_labelled_sample(
    audio_bytes: bytes,
    *,
    label: str,
    profile: str = "child_relaxed",
    mime_type: str = "audio/wav",
    speaker_note: str = "",
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Decode and store a labelled 16 kHz mono WAV clip locally and append it to manifest.jsonl."""
    norm_label = str(label or "").strip().lower()
    norm_profile = str(profile or "child_relaxed").strip().lower()
    if norm_label not in VALID_LABELS:
        raise ValueError(f"label must be one of {VALID_LABELS}, got {label!r}")
    if norm_profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {VALID_PROFILES}, got {profile!r}")

    samples, duration_s = decode_audio_to_16k_float32(audio_bytes, mime_type=mime_type)
    if duration_s < 0.3:
        raise ValueError(f"audio clip too short ({duration_s:.2f}s < 0.30s)")
    if duration_s > 30.0:
        raise ValueError(f"audio clip too long ({duration_s:.2f}s > 30.0s)")

    clips_dir = dataset_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    sample_id = f"{int(time.time())}_{norm_profile}_{norm_label}_{uuid.uuid4().hex[:6]}"
    rel_file = f"clips/{sample_id}.wav"
    wav_out = encode_float32_to_wav_bytes(samples.astype(np.float32), sample_rate=16000)
    (dataset_dir / rel_file).write_bytes(wav_out)

    record = {
        "id": sample_id,
        "file": rel_file,
        "label": norm_label,
        "profile": norm_profile,
        "duration_s": round(float(duration_s), 2),
        "speaker_note": str(speaker_note or "").strip()[:80],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    manifest_path = dataset_dir / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_manifest(dataset_dir: Path = DEFAULT_DATASET_DIR) -> list[dict[str, Any]]:
    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("label") in VALID_LABELS and item.get("profile") in VALID_PROFILES:
            rows.append(item)
    return rows


def summarize_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    *,
    min_per_class: int = 10,
) -> dict[str, Any]:
    rows = load_manifest(dataset_dir)
    by_profile: dict[str, dict[str, Any]] = {}
    for prof in VALID_PROFILES:
        comp = sum(1 for r in rows if r["profile"] == prof and r["label"] == "complete")
        incomp = sum(1 for r in rows if r["profile"] == prof and r["label"] == "incomplete")
        by_profile[prof] = {
            "complete": comp,
            "incomplete": incomp,
            "total": comp + incomp,
            "ready_for_sweep": comp >= min_per_class and incomp >= min_per_class,
        }

    latest_sweep = None
    sweep_path = dataset_dir / "latest_sweep.json"
    if sweep_path.is_file():
        try:
            latest_sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        except Exception:
            latest_sweep = None

    return {
        "dataset_dir": str(dataset_dir),
        "total_samples": len(rows),
        "min_per_class": min_per_class,
        "by_profile": by_profile,
        "latest_sweep": latest_sweep,
    }


def _sweep_group(
    rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...],
    max_false_cut_rate: float,
    min_complete_recall: float,
    min_per_class: int,
) -> dict[str, Any]:
    completes = [float(r["p_complete"]) for r in rows if r["label"] == "complete"]
    incompletes = [float(r["p_complete"]) for r in rows if r["label"] == "incomplete"]
    n_comp = len(completes)
    n_incomp = len(incompletes)

    curve: list[dict[str, Any]] = []
    recommended: dict[str, Any] | None = None
    for thr in thresholds:
        false_cuts = sum(1 for p in incompletes if p >= thr)
        true_completes = sum(1 for p in completes if p >= thr)
        fc_rate = (false_cuts / n_incomp) if n_incomp else None
        recall = (true_completes / n_comp) if n_comp else None
        point = {
            "threshold": thr,
            "false_cuts": false_cuts,
            "incomplete_total": n_incomp,
            "false_cut_rate": round(fc_rate, 4) if fc_rate is not None else None,
            "true_completes": true_completes,
            "complete_total": n_comp,
            "complete_recall": round(recall, 4) if recall is not None else None,
        }
        curve.append(point)
        if (
            recommended is None
            and n_comp >= min_per_class
            and n_incomp >= min_per_class
            and fc_rate is not None
            and recall is not None
            and fc_rate <= max_false_cut_rate
            and recall >= min_complete_recall
        ):
            recommended = point

    if n_comp < min_per_class or n_incomp < min_per_class:
        status = "HOLD"
        reason = f"insufficient_samples (complete={n_comp}/{min_per_class}, incomplete={n_incomp}/{min_per_class})"
    elif recommended is None:
        status = "HOLD"
        reason = f"no_threshold_meets_false_cut_gate (<={max_false_cut_rate*100:.1f}% false_cut, >={min_complete_recall*100:.0f}% recall)"
    else:
        status = "PASS"
        reason = f"threshold={recommended['threshold']:.2f} meets gate"

    return {
        "status": status,
        "reason": reason,
        "complete_total": n_comp,
        "incomplete_total": n_incomp,
        "recommended": recommended,
        "curve": curve,
    }


def sweep_thresholds(
    scored_rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    max_false_cut_rate: float = 0.05,
    min_complete_recall: float = 0.80,
    min_per_class: int = 10,
) -> dict[str, Any]:
    """Evaluate Smart Turn probability cutoffs per profile against the `< 5%` false-cut gate."""
    per_profile: dict[str, Any] = {}
    for prof in VALID_PROFILES:
        subset = [r for r in scored_rows if r.get("profile") == prof]
        per_profile[prof] = _sweep_group(
            subset,
            thresholds=thresholds,
            max_false_cut_rate=max_false_cut_rate,
            min_complete_recall=min_complete_recall,
            min_per_class=min_per_class,
        )
    overall = _sweep_group(
        scored_rows,
        thresholds=thresholds,
        max_false_cut_rate=max_false_cut_rate,
        min_complete_recall=min_complete_recall,
        min_per_class=min_per_class,
    )
    return {
        "gate": {
            "max_false_cut_rate": max_false_cut_rate,
            "min_complete_recall": min_complete_recall,
            "min_per_class": min_per_class,
        },
        "overall": overall,
        "by_profile": per_profile,
    }


def read_calibration_status(dataset_dir: Path = DEFAULT_DATASET_DIR) -> dict[str, Any]:
    """Read-only summary of Smart Turn calibration readiness and latest sweep gate (no raw audio)."""
    summary = summarize_dataset(dataset_dir)
    latest = summary.get("latest_sweep")
    recommend_enable = False
    if isinstance(latest, dict):
        if "recommend_enable" in latest:
            recommend_enable = bool(latest.get("recommend_enable"))
        elif isinstance(latest.get("overall"), dict):
            recommend_enable = latest["overall"].get("status") == "PASS"
    return {
        "default_mode": "vad",
        "recommend_enable": recommend_enable,
        "max_allowed_false_interrupt_rate": MAX_ALLOWED_FALSE_INTERRUPT_RATE,
        "total_samples": summary.get("total_samples", 0),
        "by_profile": summary.get("by_profile", {}),
        "has_latest_report": latest is not None,
        "privacy": {
            "raw_audio_persisted": False,
            "paths_redacted": True,
        },
    }


__all__ = [
    "AdmissionGateConfig",
    "CalibrationInputError",
    "CalibrationReport",
    "CalibrationSample",
    "CallableScorer",
    "DEFAULT_DATASET_DIR",
    "DEFAULT_MAX_WAIT_GRID_MS",
    "DEFAULT_P95_EXTRA_WAIT_BUDGET_MS",
    "DEFAULT_THRESHOLDS",
    "DEFAULT_THRESHOLD_GRID",
    "GridPointMetrics",
    "MAX_ALLOWED_FALSE_INTERRUPT_RATE",
    "PauseLabel",
    "ProfileCalibrationReport",
    "ProfileName",
    "ScoredSample",
    "VALID_LABELS",
    "VALID_PROFILES",
    "calibrate_profile",
    "decode_wav_bytes_in_memory",
    "heuristic_energy_scorer",
    "iter_samples_from_directory",
    "iter_samples_from_manifest",
    "load_manifest",
    "load_wav_in_memory",
    "percentile",
    "read_calibration_status",
    "resolve_calibrator_detector",
    "run_calibration",
    "save_labelled_sample",
    "summarize_dataset",
    "sweep_thresholds",
]
