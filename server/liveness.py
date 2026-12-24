"""Passive MiniFASNet-V2 liveness gate. Never an authentication factor.

A pass only means the current frame may continue the existing T1 member-hint
path. Failure is an unreliable observation. This module never mints a personal
memory lock and never grants administrator or L2 authority.
"""

from __future__ import annotations

import hashlib
import os
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterable, Sequence

import cv2
import numpy as np

MODEL_NAME = "minifasnet_v2.onnx"
MODEL_SHA256 = "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b"
MODEL_BYTES = 1_744_116
DEFAULT_MODEL_PATH = Path(
    "/4TNVMe3/xiaoshu-companion-runtime/models/liveness-v1"
) / MODEL_NAME
MODEL_ENV = "XIAOSHU_LIVENESS_MODEL"

INPUT_SIZE = 80
CROP_SCALE = 2.7
LABELS = ("print", "live", "replay")
LIVE_INDEX = 1
LIVE_THRESHOLD = 0.50
LATENCY_WINDOW = 128

# Hard authorization ceiling. Callers must not treat a pass as a credential.
GRANTS_PERSONAL_MEMORY = False
GRANTS_ADMIN_OR_L2 = False
T1_HINT_ONLY = True


@dataclass(frozen=True)
class LivenessResult:
    passed: bool
    label: str
    score: float
    elapsed_ms: float
    reason: str


@dataclass(frozen=True)
class LatencySnapshot:
    samples: int
    p50_ms: float | None
    p95_ms: float | None


def allows_t1_member_hint(result: LivenessResult) -> bool:
    """Liveness pass only keeps the existing T1 hint path open."""
    return bool(result.passed) and T1_HINT_ONLY


def grants_personal_memory_lock(_result: LivenessResult | None = None) -> bool:
    return GRANTS_PERSONAL_MEMORY


def grants_admin_or_l2(_result: LivenessResult | None = None) -> bool:
    return GRANTS_ADMIN_OR_L2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_model_path(environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = env.get(MODEL_ENV, "").strip()
    return Path(override) if override else DEFAULT_MODEL_PATH


def _fail(reason: str, elapsed_ms: float, *, label: str = "unknown", score: float = 0.0) -> LivenessResult:
    return LivenessResult(False, label, float(score), float(elapsed_ms), reason)


def _as_bgr(image_bgr: object) -> np.ndarray | None:
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        return None
    if image_bgr.size == 0 or min(image_bgr.shape[:2]) < 2:
        return None
    if image_bgr.dtype != np.uint8:
        if not np.issubdtype(image_bgr.dtype, np.number) or not np.isfinite(image_bgr).all():
            return None
        image_bgr = np.clip(image_bgr, 0, 255).astype(np.uint8)
    return image_bgr


def _as_box(face_box: object) -> tuple[float, float, float, float] | None:
    try:
        values = np.asarray(face_box, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if values.size < 4 or not np.isfinite(values[:4]).all():
        return None
    x, y, w, h = (float(values[0]), float(values[1]), float(values[2]), float(values[3]))
    if w < 2.0 or h < 2.0:
        return None
    return x, y, w, h


def scaled_face_crop(image_bgr: np.ndarray, face_box: Sequence[float], scale: float = CROP_SCALE) -> np.ndarray | None:
    """MiniFASNet 2.7x crop: expand around the box center, then resize to 80x80."""
    box = _as_box(face_box)
    image = _as_bgr(image_bgr)
    if box is None or image is None:
        return None
    src_h, src_w = image.shape[:2]
    x, y, box_w, box_h = box
    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, float(scale)))
    if not np.isfinite(scale) or scale <= 0:
        return None
    new_w = box_w * scale
    new_h = box_h * scale
    center_x = box_w / 2.0 + x
    center_y = box_h / 2.0 + y
    left = center_x - new_w / 2.0
    top = center_y - new_h / 2.0
    right = center_x + new_w / 2.0
    bottom = center_y + new_h / 2.0
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > src_w - 1:
        left -= right - src_w + 1
        right = src_w - 1
    if bottom > src_h - 1:
        top -= bottom - src_h + 1
        bottom = src_h - 1
    left_i, top_i = int(left), int(top)
    right_i, bottom_i = int(right), int(bottom)
    if right_i <= left_i or bottom_i <= top_i:
        return None
    patch = image[top_i : bottom_i + 1, left_i : right_i + 1]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (INPUT_SIZE, INPUT_SIZE))


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.size != 3 or not np.isfinite(values).all():
        raise ValueError("bad_logits")
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    total = float(exp.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("bad_softmax")
    return exp / total


def _percentile(samples: Sequence[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[index])


class LivenessChecker:
    """CPU-only MiniFASNet-V2 checker. Missing model or bad hash fails closed."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        expected_sha256: str | None = MODEL_SHA256,
        threshold: float = LIVE_THRESHOLD,
        session: object | None = None,
        threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else default_model_path()
        self.expected_sha256 = expected_sha256
        self.threshold = float(threshold)
        self._threads = max(1, int(threads))
        self._session = session
        self._input_name: str | None = None
        self._load_error: str | None = None
        self._lock = Lock()
        self._latencies: deque[float] = deque(maxlen=LATENCY_WINDOW)
        if session is not None:
            self._bind_session(session)
        else:
            self._ensure_session()

    def _bind_session(self, session: object) -> None:
        self._session = session
        inputs = session.get_inputs()  # type: ignore[attr-defined]
        self._input_name = inputs[0].name
        self._load_error = None

    def _ensure_session(self) -> str | None:
        if self._session is not None and self._load_error is None:
            return None
        if self._load_error is not None and self._session is None:
            return self._load_error
        path = self.model_path
        if not path.is_file():
            self._load_error = "missing_model"
            return self._load_error
        if self.expected_sha256 is not None:
            try:
                actual = sha256_file(path)
            except OSError:
                self._load_error = "missing_model"
                return self._load_error
            if actual != self.expected_sha256:
                self._load_error = "sha256_mismatch"
                return self._load_error
        try:
            import onnxruntime as ort
        except ImportError:
            self._load_error = "onnxruntime_missing"
            return self._load_error
        options = ort.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception:
            self._load_error = "load_failed"
            return self._load_error
        self._bind_session(session)
        return None

    def latency(self) -> LatencySnapshot:
        samples = list(self._latencies)
        return LatencySnapshot(
            samples=len(samples),
            p50_ms=None if not samples else float(statistics.median(samples)),
            p95_ms=_percentile(samples, 95.0),
        )

    def _record(self, elapsed_ms: float) -> None:
        self._latencies.append(float(elapsed_ms))

    def check(self, image_bgr: object, face_box: object) -> LivenessResult:
        started = time.perf_counter()
        try:
            result = self._check(image_bgr, face_box, started)
        except Exception:
            elapsed = (time.perf_counter() - started) * 1000.0
            result = _fail("inference_error", elapsed)
        self._record(result.elapsed_ms)
        return result

    def _check(self, image_bgr: object, face_box: object, started: float) -> LivenessResult:
        image = _as_bgr(image_bgr)
        if image is None:
            return _fail("invalid_image", (time.perf_counter() - started) * 1000.0)
        if _as_box(face_box) is None:
            return _fail("invalid_box", (time.perf_counter() - started) * 1000.0)
        with self._lock:
            load_error = self._ensure_session()
            if load_error:
                return _fail(load_error, (time.perf_counter() - started) * 1000.0)
            crop = scaled_face_crop(image, face_box)
            if crop is None:
                return _fail("invalid_box", (time.perf_counter() - started) * 1000.0)
            tensor = np.transpose(crop.astype(np.float32), (2, 0, 1))[np.newaxis, ...]
            try:
                outputs = self._session.run(None, {self._input_name: tensor})  # type: ignore[union-attr]
                probs = _softmax(np.asarray(outputs[0]))
            except Exception:
                return _fail("inference_error", (time.perf_counter() - started) * 1000.0)
        label_index = int(np.argmax(probs))
        label = LABELS[label_index]
        live_score = float(probs[LIVE_INDEX])
        elapsed = (time.perf_counter() - started) * 1000.0
        if label != "live":
            return LivenessResult(False, label, live_score, elapsed, label)
        if live_score < self.threshold:
            return LivenessResult(False, "live", live_score, elapsed, "low_score")
        return LivenessResult(True, "live", live_score, elapsed, "ok")

    def check_frame(self, image_bgr: object, face_boxes: Iterable[object] | None) -> LivenessResult:
        """Any failed face rejects the whole frame. Empty detections fail closed."""
        started = time.perf_counter()
        boxes = list(face_boxes or [])
        if not boxes:
            result = _fail("no_face", (time.perf_counter() - started) * 1000.0)
            self._record(result.elapsed_ms)
            return result
        last = _fail("no_face", 0.0)
        for box in boxes:
            last = self.check(image_bgr, box)
            if not last.passed:
                elapsed = (time.perf_counter() - started) * 1000.0
                return LivenessResult(False, last.label, last.score, elapsed, "multi_face_reject")
        elapsed = (time.perf_counter() - started) * 1000.0
        return LivenessResult(True, last.label, last.score, elapsed, "ok")


_DEFAULT: LivenessChecker | None = None
_DEFAULT_LOCK = Lock()


def get_checker() -> LivenessChecker:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = LivenessChecker()
        return _DEFAULT


def reset_checker() -> None:
    global _DEFAULT
    with _DEFAULT_LOCK:
        _DEFAULT = None


def check_liveness(image_bgr: object, face_box: object) -> LivenessResult:
    """Return live / print / replay for one face crop. Fail-closed on any error."""
    return get_checker().check(image_bgr, face_box)


def check_frame_liveness(image_bgr: object, face_boxes: Iterable[object] | None) -> LivenessResult:
    return get_checker().check_frame(image_bgr, face_boxes)
