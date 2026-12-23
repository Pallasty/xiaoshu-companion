from __future__ import annotations

import io
import os
import struct
import wave

import numpy as np
from fastapi.testclient import TestClient

from server.asr import decode_audio_to_16k_float32, normalize_audio_samples
from server.rust_media import RUST_MEDIA


def _build_wav(samples_f32: np.ndarray, *, sample_rate: int, channels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if channels > 1:
            interleaved = np.repeat(samples_f32[:, None], channels, axis=1).reshape(-1)
        else:
            interleaved = samples_f32
        if sampwidth == 2:
            pcm = np.clip(interleaved * 32767.0, -32768, 32767).astype("<i2").tobytes()
        elif sampwidth == 3:
            ints = np.clip(interleaved * 8388607.0, -8388608, 8388607).astype(np.int32)
            raw = bytearray()
            for v in ints:
                iv = int(v) & 0xFFFFFF
                raw.extend((iv & 0xFF, (iv >> 8) & 0xFF, (iv >> 16) & 0xFF))
            pcm = bytes(raw)
        else:
            raise ValueError("unsupported test sampwidth")
        wf.writeframes(pcm)
    return buf.getvalue()


def test_rust_media_core_is_loaded_and_reports_abi() -> None:
    assert RUST_MEDIA.active is True
    st = RUST_MEDIA.status_dict()
    assert st["rust_media_core"] is True
    assert st["abi_version"] == 1
    assert st["lib_path"].endswith("libxiaoshu_media_core.so")


def test_decode_48k_stereo_and_24bit_wav_without_ffmpeg_subprocess(monkeypatch) -> None:
    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError("ffmpeg subprocess should not be invoked for WAV when Rust media core is active")

    monkeypatch.setattr("server.asr.subprocess.run", _forbid_subprocess)

    # 0.5s @ 48kHz stereo 16-bit PCM -> 8000 samples @ 16kHz
    t = np.arange(24_000, dtype=np.float32) / 48_000.0
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    wav48 = _build_wav(sig, sample_rate=48_000, channels=2, sampwidth=2)
    out, dur = decode_audio_to_16k_float32(wav48, "audio/wav")
    assert len(out) == 8_000
    assert abs(dur - 0.5) < 1e-4
    assert 0.32 < float(np.max(np.abs(out))) < 0.45

    # 0.25s @ 44.1kHz mono 24-bit PCM -> ~4000 samples @ 16kHz
    t2 = np.arange(11_025, dtype=np.float32) / 44_100.0
    sig2 = 0.3 * np.sin(2.0 * np.pi * 300.0 * t2)
    wav24 = _build_wav(sig2, sample_rate=44_100, channels=1, sampwidth=3)
    out2, dur2 = decode_audio_to_16k_float32(wav24, "audio/wav")
    assert 3_995 <= len(out2) <= 4_005
    assert abs(dur2 - 0.25) < 0.005


def test_rust_normalize_and_vad_matches_python_reference() -> None:
    t = np.arange(16_000, dtype=np.float32) / 16_000.0
    sig = (0.04 * np.sin(2.0 * np.pi * 320.0 * t) + 0.015).astype(np.float32)
    rust_out = normalize_audio_samples(sig, target_peak=0.72)

    # Pure Python reference
    centered = sig - float(np.mean(sig))
    gain = min(6.0, 0.72 / float(np.max(np.abs(centered))))
    py_out = np.clip(centered * gain, -1.0, 1.0).astype(np.float32)

    assert np.allclose(rust_out, py_out, atol=1e-4)

    native = RUST_MEDIA.normalize_and_vad_f32(sig, target_peak=0.72, sample_rate=16000)
    assert native is not None
    _, stats = native
    assert stats.applied_gain > 5.0
    assert stats.speech_ratio > 0.9


def test_rust_vision_diff_and_crop_box_accuracy() -> None:
    h, w = 240, 360
    img1 = np.full((h, w, 3), 240, dtype=np.uint8)
    img2 = img1.copy()
    img2[160:220, 250:340] = (20, 30, 200)

    diff = RUST_MEDIA.two_frame_diff_grid(img1, img2, threshold=22.0)
    assert diff is not None
    assert diff.changed_pixels == 60 * 90
    assert diff.bbox == (250, 160, 339, 219)
    assert diff.grid_pct[8] > 50.0  # bottom-right cell

    # Dense high-contrast horizontal lines in top-left quadrant
    dense = np.full((h, w, 3), 248, dtype=np.uint8)
    dense[10:90:2, 10:150] = (15, 20, 30)
    box = RUST_MEDIA.find_dense_crop_box(dense, grad_threshold=18.0)
    assert box is not None
    x0, y0, x1, y1, score = box
    assert x0 == 0 and y0 == 0
    assert score > 0.1


def test_api_vision_lenses_exposes_rust_native_accel_flag() -> None:
    os.environ["XIAOSHU_SKIP_WARMUP"] = "1"
    from server.app import app

    with TestClient(app) as client:
        resp = client.get("/api/vision/lenses")
        assert resp.status_code == 200
        body = resp.json()
        assert body["native_accel"]["rust_media_core"] is True
        assert body["native_accel"]["abi_version"] == 1
