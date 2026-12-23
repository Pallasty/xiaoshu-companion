"""Smart Turn endpoint detection for the voice pipeline (W2).

Decides whether a speaker has *finished* their turn, rather than merely
paused. A plain VAD silence timer cuts off children and elders mid-thought;
the Smart Turn model looks at the acoustic content of the last 8 seconds and
returns the probability that the utterance is complete.

Design rules:

* numpy-only feature path (no transformers / torch dependency). The log-mel
  front-end mirrors the Whisper feature extractor that Smart Turn was trained
  with. Upstream reference: pipecat's vendored numpy port
  (BSD-2-Clause, pipecat-ai/pipecat) of HuggingFace transformers'
  `WhisperFeatureExtractor` (Apache-2.0).
* CPU-only onnxruntime, single thread by default. Nothing touches the MI50.
* Model weights live outside git. The SHA-256 is pinned; a mismatch or a
  missing file degrades to VAD-only behaviour instead of raising into the
  voice loop.
* Default mode is `vad` (no model). Enabling Smart Turn is an explicit opt-in
  through `XIAOSHU_TURN_DETECTOR=smart_turn`, so production behaviour does not
  change until the W-INT integration gate wires this controller into the pipe.

This module is pure logic: it takes 16 kHz mono float32 frames and returns
events. Time is derived from sample counts, so behaviour is deterministic and
testable without a real clock.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 8
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS  # 128000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
N_FRAMES = WINDOW_SAMPLES // HOP_LENGTH  # 800
COMPLETE_THRESHOLD = 0.5
_PROB_TOLERANCE = 1e-4

SMART_TURN_V32_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
DEFAULT_MODEL_PATH = Path("/4TNVMe3/xiaoshu-companion-runtime/models/turn-v1/smart-turn-v3.2-cpu.onnx")
TURN_MODE_ENV = "XIAOSHU_TURN_DETECTOR"
TURN_MODEL_ENV = "XIAOSHU_TURN_MODEL"


class TurnModelUnavailable(RuntimeError):
    """The Smart Turn model cannot be used. `reason` is a short machine tag."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class TurnModelError(RuntimeError):
    """The model ran but produced an unusable output."""


# ---------------------------------------------------------------------------
# Feature extraction (numpy only)
# ---------------------------------------------------------------------------


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0
    freq = np.asarray(freq, dtype=np.float64)
    linear = 3.0 * freq / 200.0
    log_part = min_log_mel + np.log(np.maximum(freq, 1e-10) / min_log_hz) / logstep
    return np.where(freq >= min_log_hz, log_part, linear)


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0
    mel = np.asarray(mel, dtype=np.float64)
    linear = 200.0 * mel / 3.0
    log_part = min_log_hz * np.exp(logstep * (mel - min_log_mel))
    return np.where(mel >= min_log_mel, log_part, linear)


def _build_slaney_mel_filters(
    n_freq_bins: int = N_FFT // 2 + 1,
    n_mels: int = N_MELS,
    f_min: float = 0.0,
    f_max: float = 8000.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Slaney-normalised triangular mel filterbank, shape (n_freq_bins, n_mels)."""
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freq_bins)
    mel_points = np.linspace(_hz_to_mel_slaney(f_min), _hz_to_mel_slaney(f_max), n_mels + 2)
    filter_freqs = _mel_to_hz_slaney(mel_points)
    filter_diff = np.diff(filter_freqs)
    slopes = filter_freqs[np.newaxis, :] - fft_freqs[:, np.newaxis]
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    return (filters * enorm[np.newaxis, :]).astype(np.float64)


_MEL_FILTERS = _build_slaney_mel_filters()
# Periodic Hann window, as used by Whisper's STFT.
_HANN = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float64)


def sanitize_frame(frame: np.ndarray) -> np.ndarray:
    """Return a 1-D float32 array with NaN/Inf replaced and clipped to [-1, 1]."""
    arr = np.asarray(frame)
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D mono audio, got shape {arr.shape}")
    arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0)


def last_window(audio: np.ndarray) -> np.ndarray:
    """Keep the last 8 s of audio; left-pad with silence when shorter."""
    arr = sanitize_frame(audio)
    if arr.size >= WINDOW_SAMPLES:
        return arr[-WINDOW_SAMPLES:].copy()
    out = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    if arr.size:
        out[-arr.size :] = arr
    return out


def log_mel_features(audio: np.ndarray) -> np.ndarray:
    """Whisper-style log-mel of the last 8 s. Returns float32 (80, 800)."""
    window = last_window(audio).astype(np.float64)
    window = (window - window.mean()) / math.sqrt(window.var() + 1e-7)
    padded = np.pad(window, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    spectrum = np.fft.rfft(frames * _HANN, n=N_FFT, axis=-1)
    power = np.abs(spectrum) ** 2  # (801, 201)
    mel = np.maximum(1e-10, power @ _MEL_FILTERS)  # (801, 80)
    log_mel = np.log10(mel).T[:, :-1]  # drop the trailing centre frame -> (80, 800)
    log_mel = np.maximum(log_mel, log_mel.max() - 8.0)
    return ((log_mel + 4.0) / 4.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


class TurnProbabilityModel(Protocol):
    def predict_probability(self, audio: np.ndarray) -> float:
        """Return P(turn complete) in [0, 1] for the given 16 kHz audio."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SmartTurnOnnxDetector:
    """Smart Turn v3.2 inference on CPU via onnxruntime."""

    def __init__(
        self,
        model_path: Path,
        *,
        expected_sha256: str | None = SMART_TURN_V32_SHA256,
        threads: int = 1,
    ) -> None:
        if not model_path.is_file():
            raise TurnModelUnavailable("missing", str(model_path))
        if expected_sha256 is not None:
            actual = sha256_file(model_path)
            if actual != expected_sha256:
                raise TurnModelUnavailable("sha256_mismatch", f"got {actual}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise TurnModelUnavailable("onnxruntime_missing", str(exc)) from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # onnxruntime raises a wide range of types here
            raise TurnModelUnavailable("load_failed", str(exc)) from exc
        self._init_session()

    @classmethod
    def from_session(cls, session: object) -> SmartTurnOnnxDetector:
        """Wrap an already-built session (tests and benchmarks)."""
        obj = cls.__new__(cls)
        obj._session = session
        obj._init_session()
        return obj

    def _init_session(self) -> None:
        self._input_name = self._session.get_inputs()[0].name  # type: ignore[attr-defined]
        # Self-check on the raw (unclamped) output: the exported graph must
        # already emit a probability, otherwise every decision would be wrong.
        try:
            probe = self._raw_probability(np.zeros(SAMPLE_RATE, dtype=np.float32))
        except TurnModelError as exc:
            raise TurnModelUnavailable("probe_failed", str(exc)) from exc
        if not -_PROB_TOLERANCE <= probe <= 1.0 + _PROB_TOLERANCE:
            raise TurnModelUnavailable("output_out_of_range", f"probe={probe}")

    def _raw_probability(self, audio: np.ndarray) -> float:
        features = log_mel_features(audio)[np.newaxis, :, :]
        outputs = self._session.run(None, {self._input_name: features})  # type: ignore[attr-defined]
        value = float(np.asarray(outputs[0], dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(value):
            raise TurnModelError("non-finite model output")
        return value

    def predict_probability(self, audio: np.ndarray) -> float:
        value = self._raw_probability(audio)
        if not -_PROB_TOLERANCE <= value <= 1.0 + _PROB_TOLERANCE:
            # A graph that stops emitting probabilities must not silently drive turn decisions.
            raise TurnModelError(f"model output out of range: {value}")
        return min(max(value, 0.0), 1.0)


def build_turn_detector(
    environ: Mapping[str, str] | None = None,
) -> tuple[TurnProbabilityModel | None, str]:
    """Pick the detector from env. Returns (model_or_None, status_tag).

    `status_tag` is `vad` when Smart Turn is off, `smart_turn` when loaded, and
    `vad_fallback:<reason>` when Smart Turn was requested but cannot be used.
    """
    env = os.environ if environ is None else environ
    mode = env.get(TURN_MODE_ENV, "vad").strip().lower()
    if mode != "smart_turn":
        return None, "vad"
    model_path = Path(env.get(TURN_MODEL_ENV, str(DEFAULT_MODEL_PATH)))
    try:
        return SmartTurnOnnxDetector(model_path), "smart_turn"
    except TurnModelUnavailable as exc:
        logger.warning("smart turn unavailable, using VAD-only endpointing: %s", exc)
        return None, f"vad_fallback:{exc.reason}"


# ---------------------------------------------------------------------------
# Endpointing controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnProfile:
    """Endpointing timing for one user population. All values in milliseconds.

    `min_silence_ms`: trailing silence before the model is consulted.
    `max_wait_ms`: an utterance judged incomplete is force-ended after this much
    silence (the `stop_secs` fallback in pipecat terms).
    """

    name: str
    min_silence_ms: int
    max_wait_ms: int
    min_utterance_ms: int = 300
    complete_threshold: float = COMPLETE_THRESHOLD

    def __post_init__(self) -> None:
        if self.min_silence_ms <= 0:
            raise ValueError("min_silence_ms must be positive")
        if self.max_wait_ms < self.min_silence_ms:
            raise ValueError("max_wait_ms must be >= min_silence_ms")
        if not 0.0 < self.complete_threshold < 1.0:
            raise ValueError("complete_threshold must be in (0, 1)")


# Starting values, to be tuned on recorded household audio (see docs/TURN_DETECTION.md).
PROFILES: dict[str, TurnProfile] = {
    "standard": TurnProfile("standard", min_silence_ms=200, max_wait_ms=1500),
    "child_relaxed": TurnProfile("child_relaxed", min_silence_ms=300, max_wait_ms=2500),
    "elder_slow": TurnProfile("elder_slow", min_silence_ms=400, max_wait_ms=3000),
}


@dataclass(frozen=True)
class TurnDecision:
    complete: bool
    probability: float | None
    reason: str


TurnEventKind = Literal["speech_start", "turn_complete", "turn_discarded"]


@dataclass(frozen=True)
class TurnEvent:
    kind: TurnEventKind
    reason: str = ""
    probability: float | None = None
    audio: np.ndarray | None = field(default=None, compare=False)


class AdaptiveTurnController:
    """Frame-driven endpointer. Feed 16 kHz frames; receive turn events.

    `is_speech` comes from the upstream VAD when provided. Otherwise a simple
    RMS gate is used, which is only a fallback for tests and the bench script.
    """

    def __init__(
        self,
        *,
        profile: TurnProfile = PROFILES["standard"],
        detector: TurnProbabilityModel | None = None,
        sample_rate: int = SAMPLE_RATE,
        rms_threshold: float = 0.01,
        max_utterance_s: float = 30.0,
    ) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"turn detection requires {SAMPLE_RATE} Hz audio")
        self._profile = profile
        self._detector = detector
        self._sample_rate = sample_rate
        self._rms_threshold = rms_threshold
        self._max_samples = int(max_utterance_s * sample_rate)
        self._reset()

    @property
    def profile(self) -> TurnProfile:
        return self._profile

    def _reset(self) -> None:
        self._active = False
        self._chunks: list[np.ndarray] = []
        self._utter_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._evaluated = False
        self._pending_probability: float | None = None

    def _ms(self, samples: int) -> float:
        return 1000.0 * samples / self._sample_rate

    def feed(self, frame: np.ndarray, *, is_speech: bool | None = None) -> list[TurnEvent]:
        clean = sanitize_frame(frame)
        if clean.size == 0:
            return []
        speech = is_speech if is_speech is not None else self._rms(clean) >= self._rms_threshold
        n = clean.size

        if not self._active:
            if not speech:
                return []
            self._active = True
            self._chunks = [clean]
            self._utter_samples = n
            self._speech_samples = n
            self._silence_samples = 0
            self._evaluated = False
            self._pending_probability = None
            return [TurnEvent("speech_start")]

        self._chunks.append(clean)
        self._utter_samples += n

        if speech:
            self._speech_samples += n
            self._silence_samples = 0
            self._evaluated = False
            self._pending_probability = None
            if self._utter_samples >= self._max_samples:
                return [self._finish("max_utterance", None)]
            return []

        self._silence_samples += n
        silence_ms = self._ms(self._silence_samples)
        if silence_ms >= self._profile.min_silence_ms and not self._evaluated:
            if self._ms(self._speech_samples) < self._profile.min_utterance_ms:
                self._reset()
                return [TurnEvent("turn_discarded", reason="too_short")]
            self._evaluated = True
            decision = self._decide()
            self._pending_probability = decision.probability
            if decision.complete:
                return [self._finish(decision.reason, decision.probability)]

        if silence_ms >= self._profile.max_wait_ms:
            return [self._finish("max_wait", self._pending_probability)]
        if self._utter_samples >= self._max_samples:
            return [self._finish("max_utterance", self._pending_probability)]
        return []

    def _decide(self) -> TurnDecision:
        if self._detector is None:
            return TurnDecision(True, None, "vad_only")
        audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        try:
            probability = float(self._detector.predict_probability(audio))
        except Exception as exc:  # noqa: BLE001 - the voice loop must never die on a model fault
            logger.warning("turn detector failed, ending turn on silence: %s", exc)
            return TurnDecision(True, None, "detector_error")
        complete = probability >= self._profile.complete_threshold
        return TurnDecision(
            complete, probability, "smart_turn_complete" if complete else "smart_turn_incomplete"
        )

    def _finish(self, reason: str, probability: float | None) -> TurnEvent:
        audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        self._reset()
        return TurnEvent("turn_complete", reason=reason, probability=probability, audio=audio)

    def _rms(self, frame: np.ndarray) -> float:
        return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


__all__ = [
    "AdaptiveTurnController",
    "COMPLETE_THRESHOLD",
    "DEFAULT_MODEL_PATH",
    "PROFILES",
    "SAMPLE_RATE",
    "SMART_TURN_V32_SHA256",
    "SmartTurnOnnxDetector",
    "TurnDecision",
    "TurnEvent",
    "TurnModelError",
    "TurnModelUnavailable",
    "TurnProbabilityModel",
    "TurnProfile",
    "build_turn_detector",
    "last_window",
    "log_mel_features",
]
