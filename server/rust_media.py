"""Zero-overhead Python ctypes bridge to the Rust `xiaoshu-media-core` native library.

Gracefully degrades to pure-Python/NumPy fallbacks if the `.so` is absent or incompatible,
so unit tests and development environments without Rust never break.
"""

from __future__ import annotations

import ctypes
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("xiaoshu.rust_media")

EXPECTED_ABI_VERSION = 1


class _CTwoFrameDiffResult(ctypes.Structure):
    _fields_ = [
        ("overall_pct", ctypes.c_float),
        ("grid_pct", ctypes.c_float * 9),
        ("changed_pixels", ctypes.c_uint32),
        ("min_x", ctypes.c_uint32),
        ("min_y", ctypes.c_uint32),
        ("max_x", ctypes.c_uint32),
        ("max_y", ctypes.c_uint32),
    ]


class _CCropBoxResult(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_uint32),
        ("y0", ctypes.c_uint32),
        ("x1", ctypes.c_uint32),
        ("y1", ctypes.c_uint32),
        ("density_score", ctypes.c_float),
    ]


class _CAudioNormalizeResult(ctypes.Structure):
    _fields_ = [
        ("rms_before", ctypes.c_float),
        ("peak_before", ctypes.c_float),
        ("applied_gain", ctypes.c_float),
        ("speech_ratio", ctypes.c_float),
        ("trim_start", ctypes.c_uint32),
        ("trim_end", ctypes.c_uint32),
    ]


class _CDecodedAudioBuffer(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.POINTER(ctypes.c_float)),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
        ("sample_rate", ctypes.c_uint32),
        ("source_channels", ctypes.c_uint16),
        ("source_bits", ctypes.c_uint16),
        ("status", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class TwoFrameDiffNative:
    overall_pct: float
    grid_pct: tuple[float, ...]
    changed_pixels: int
    bbox: tuple[int, int, int, int]  # (min_x, min_y, max_x, max_y)


@dataclass(frozen=True)
class AudioNormVadStats:
    rms_before: float
    peak_before: float
    applied_gain: float
    speech_ratio: float
    trim_start: int
    trim_end: int


def _candidate_lib_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = os.environ.get("XIAOSHU_RUST_MEDIA_LIB", "").strip()
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    paths.extend(
        [
            Path("/4TNVMe3/xiaoshu-companion-runtime/lib/libxiaoshu_media_core.so"),
            Path("/4TNVMe3/xiaoshu-companion-runtime/cargo-target/release/libxiaoshu_media_core.so"),
            repo_root / "rust" / "xiaoshu-media-core" / "target" / "release" / "libxiaoshu_media_core.so",
        ]
    )
    return paths


class _RustMediaBridge:
    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self.lib_path: str = ""
        self.abi_version: int = 0
        self._load()

    def _load(self) -> None:
        if os.environ.get("XIAOSHU_DISABLE_RUST_MEDIA", "0") == "1":
            return
        for cand in _candidate_lib_paths():
            if not cand.exists():
                continue
            try:
                lib = ctypes.CDLL(str(cand))
                lib.xmc_abi_version.argtypes = []
                lib.xmc_abi_version.restype = ctypes.c_uint32
                abi = int(lib.xmc_abi_version())
                if abi != EXPECTED_ABI_VERSION:
                    logger.warning("Ignoring Rust media lib %s: ABI %d != %d", cand, abi, EXPECTED_ABI_VERSION)
                    continue

                lib.xmc_decode_wav_to_16k_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
                lib.xmc_decode_wav_to_16k_f32.restype = _CDecodedAudioBuffer

                lib.xmc_free_f32_buf.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
                lib.xmc_free_f32_buf.restype = None

                lib.xmc_normalize_and_vad_f32.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_float,
                ]
                lib.xmc_normalize_and_vad_f32.restype = _CAudioNormalizeResult

                lib.xmc_two_frame_diff_grid.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                ]
                lib.xmc_two_frame_diff_grid.restype = _CTwoFrameDiffResult

                lib.xmc_find_dense_crop_box.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                ]
                lib.xmc_find_dense_crop_box.restype = _CCropBoxResult

                self._lib = lib
                self.lib_path = str(cand)
                self.abi_version = abi
                logger.info("Loaded Rust xiaoshu-media-core native accel (ABI=%d): %s", abi, cand)
                return
            except Exception as exc:
                logger.warning("Failed to load Rust media lib %s: %s", cand, exc)

    @property
    def active(self) -> bool:
        return self._lib is not None

    def status_dict(self) -> dict[str, Any]:
        return {
            "rust_media_core": self.active,
            "abi_version": self.abi_version,
            "lib_path": self.lib_path,
        }

    def decode_wav_to_16k_f32(self, wav_bytes: bytes, target_rate: int = 16000) -> tuple[np.ndarray, float] | None:
        if self._lib is None or not wav_bytes:
            return None
        buf = ctypes.create_string_buffer(wav_bytes, len(wav_bytes))
        res = self._lib.xmc_decode_wav_to_16k_f32(ctypes.cast(buf, ctypes.c_void_p), len(wav_bytes), int(target_rate))
        if res.status != 0:
            if res.ptr:
                self._lib.xmc_free_f32_buf(res.ptr, res.len, res.cap)
            return None
        try:
            if res.len == 0 or not res.ptr:
                return np.zeros(0, dtype=np.float32), 0.0
            arr = np.ctypeslib.as_array(res.ptr, shape=(res.len,)).copy()
            rate = float(res.sample_rate or target_rate or 16000)
            return arr, len(arr) / rate
        finally:
            if res.ptr:
                self._lib.xmc_free_f32_buf(res.ptr, res.len, res.cap)

    def normalize_and_vad_f32(
        self,
        samples: np.ndarray,
        *,
        target_peak: float = 0.72,
        sample_rate: int = 16000,
        silence_rms_thresh: float = 0.015,
    ) -> tuple[np.ndarray, AudioNormVadStats] | None:
        if self._lib is None:
            return None
        arr = np.ascontiguousarray(samples, dtype=np.float32).copy()
        if arr.size == 0:
            return arr, AudioNormVadStats(0.0, 0.0, 1.0, 0.0, 0, 0)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        res = self._lib.xmc_normalize_and_vad_f32(
            ptr,
            arr.size,
            ctypes.c_float(target_peak),
            int(sample_rate),
            ctypes.c_float(silence_rms_thresh),
        )
        return arr, AudioNormVadStats(
            rms_before=float(res.rms_before),
            peak_before=float(res.peak_before),
            applied_gain=float(res.applied_gain),
            speech_ratio=float(res.speech_ratio),
            trim_start=int(res.trim_start),
            trim_end=int(res.trim_end),
        )

    def two_frame_diff_grid(
        self,
        rgb1: np.ndarray,
        rgb2: np.ndarray,
        *,
        threshold: float = 22.0,
    ) -> TwoFrameDiffNative | None:
        if self._lib is None:
            return None
        a1 = np.ascontiguousarray(rgb1, dtype=np.uint8)
        a2 = np.ascontiguousarray(rgb2, dtype=np.uint8)
        if a1.ndim != 3 or a1.shape[2] != 3 or a1.shape != a2.shape:
            return None
        h, w, _ = a1.shape
        res = self._lib.xmc_two_frame_diff_grid(
            a1.ctypes.data_as(ctypes.c_void_p),
            a2.ctypes.data_as(ctypes.c_void_p),
            int(w),
            int(h),
            ctypes.c_float(threshold),
        )
        return TwoFrameDiffNative(
            overall_pct=float(res.overall_pct),
            grid_pct=tuple(float(res.grid_pct[i]) for i in range(9)),
            changed_pixels=int(res.changed_pixels),
            bbox=(int(res.min_x), int(res.min_y), int(res.max_x), int(res.max_y)),
        )

    def find_dense_crop_box(
        self,
        rgb: np.ndarray,
        *,
        grad_threshold: float = 18.0,
    ) -> tuple[int, int, int, int, float] | None:
        if self._lib is None:
            return None
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        h, w, _ = arr.shape
        res = self._lib.xmc_find_dense_crop_box(
            arr.ctypes.data_as(ctypes.c_void_p),
            int(w),
            int(h),
            ctypes.c_float(grad_threshold),
        )
        return int(res.x0), int(res.y0), int(res.x1), int(res.y1), float(res.density_score)


RUST_MEDIA = _RustMediaBridge()
