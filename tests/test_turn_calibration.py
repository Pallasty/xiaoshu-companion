"""Tests for privacy-safe, in-memory Smart Turn household pause calibration (3E)."""

from __future__ import annotations

import io
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from scripts import calibrate_turn_detector as cli
from server import turn_calibration as tc
from server import turn_detector as td

SR = td.SAMPLE_RATE


def _make_wav_bytes(
    audio: np.ndarray,
    *,
    sample_rate: int = SR,
    channels: int = 1,
    sampwidth: int = 2,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(sample_rate)
        if sampwidth == 2:
            pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
            if channels > 1:
                pcm = np.repeat(pcm[:, np.newaxis], channels, axis=1).reshape(-1)
            handle.writeframes(pcm.tobytes())
        else:
            handle.writeframes(bytes(audio.size * channels))
    return buf.getvalue()


def _tone(seconds: float, amp: float = 0.3, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _coded_clip(score_tag: float) -> np.ndarray:
    """Encode a deterministic tag in the first sample so a pure scorer can read it."""
    arr = np.zeros(SR // 4, dtype=np.float32)
    arr[0] = float(np.clip(score_tag, 0.0, 1.0))
    return arr


def _tag_scorer(audio: np.ndarray) -> float:
    return float(audio[0]) if audio.size else 0.5


def _build_profile_samples(
    profile: str,
    *,
    complete_scores: list[float],
    incomplete_scores: list[float],
    incomplete_pause_ms: float | None = None,
) -> list[tc.CalibrationSample]:
    items: list[tc.CalibrationSample] = []
    for idx, sc in enumerate(complete_scores):
        items.append(
            tc.CalibrationSample(
                sample_id=f"{profile}_c_{idx}",
                profile=profile,
                label="complete",
                audio=_coded_clip(sc),
            )
        )
    for idx, sc in enumerate(incomplete_scores):
        items.append(
            tc.CalibrationSample(
                sample_id=f"{profile}_i_{idx}",
                profile=profile,
                label="incomplete",
                audio=_coded_clip(sc),
                pause_ms=incomplete_pause_ms,
            )
        )
    return items


# ---------------------------------------------------------------------------
# In-memory WAV decoding & input loaders
# ---------------------------------------------------------------------------


def test_decode_wav_bytes_mono_16k_and_stereo_48k() -> None:
    src = _tone(0.5, amp=0.4)
    mono_bytes = _make_wav_bytes(src, sample_rate=16_000, channels=1)
    decoded = tc.decode_wav_bytes_in_memory(mono_bytes)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert decoded.size == src.size
    assert np.isfinite(decoded).all()

    t48 = np.arange(int(0.5 * 48_000)) / 48_000
    src48 = (0.3 * np.sin(2 * np.pi * 220.0 * t48)).astype(np.float32)
    stereo_bytes = _make_wav_bytes(src48, sample_rate=48_000, channels=2)
    resampled = tc.decode_wav_bytes_in_memory(stereo_bytes)
    assert resampled.dtype == np.float32
    assert abs(resampled.size - int(0.5 * 16_000)) <= 4


def test_decode_wav_rejects_non_16bit_pcm() -> None:
    bad_bytes = _make_wav_bytes(np.zeros(100, dtype=np.float32), sampwidth=1)
    with pytest.raises(tc.CalibrationInputError):
        tc.decode_wav_bytes_in_memory(bad_bytes)


def test_directory_and_manifest_loaders_redact_paths_and_persist_nothing(tmp_path: Path) -> None:
    clip_dir = tmp_path / "temp_family_recordings"
    c_dir = clip_dir / "child_relaxed" / "complete"
    i_dir = clip_dir / "child_relaxed" / "incomplete"
    c_dir.mkdir(parents=True)
    i_dir.mkdir(parents=True)

    secret_complete = c_dir / "secret_bedroom_kid_complete_01.wav"
    secret_incomplete = i_dir / "secret_bedroom_kid_thinking_02.wav"
    secret_complete.write_bytes(_make_wav_bytes(np.concatenate([_tone(0.6), _silence(0.4)])))
    secret_incomplete.write_bytes(_make_wav_bytes(_tone(0.8)))

    files_before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    report = tc.run_calibration(
        tc.iter_samples_from_directory(clip_dir),
        detector=tc.heuristic_energy_scorer,
        gate=tc.AdmissionGateConfig(min_complete_samples=1, min_incomplete_samples=1),
    )
    files_after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

    assert files_before == files_after  # zero raw audio copies or sidecar files
    raw_json = report.to_json()
    assert "secret_bedroom_kid" not in raw_json
    assert str(tmp_path) not in raw_json
    assert report.privacy == {
        "raw_audio_persisted": False,
        "in_memory_only": True,
        "paths_redacted": True,
    }

    # Manifest JSONL with pause_ms
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "path": str(secret_complete.relative_to(tmp_path)),
                "profile": "child_relaxed",
                "label": "complete",
            }
        )
        + "\n"
        + json.dumps(
            {
                "path": str(secret_incomplete.relative_to(tmp_path)),
                "profile": "child_relaxed",
                "label": "incomplete",
                "pause_ms": 900,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = list(tc.iter_samples_from_manifest(manifest))
    assert len(loaded) == 2
    assert loaded[1].pause_ms == 900.0


# ---------------------------------------------------------------------------
# Hard admission gate: passing & counterexample cases
# ---------------------------------------------------------------------------


def test_hard_gate_recommends_enable_when_all_profiles_pass() -> None:
    samples: list[tc.CalibrationSample] = []
    for prof in ("child_relaxed", "standard", "elder_slow"):
        samples.extend(
            _build_profile_samples(
                prof,
                complete_scores=[0.88] * 24,
                incomplete_scores=[0.22] * 24,
                incomplete_pause_ms=700.0,
            )
        )

    report = tc.run_calibration(samples, detector=_tag_scorer)
    assert report.recommend_enable is True
    assert report.fallback_mode == "vad"
    assert report.failure_reasons == ()
    for prof in ("child_relaxed", "standard", "elder_slow"):
        rep = report.profiles[prof]
        assert rep.recommend_enable is True
        assert rep.recommended_params is not None
        assert rep.best_candidate is not None
        assert rep.best_candidate.false_interrupt_rate < 0.05
        assert rep.best_candidate.p95_extra_wait_ms <= rep.p95_budget_ms
        assert rep.best_candidate.complete_recall >= 0.80


def test_hard_gate_rejects_insufficient_samples() -> None:
    # 8 complete + 8 incomplete (matching W2 smoke set size) must NEVER pass default min=20
    samples = _build_profile_samples(
        "child_relaxed",
        complete_scores=[0.95] * 8,
        incomplete_scores=[0.05] * 8,
    )
    report = tc.run_calibration(samples, detector=_tag_scorer)
    assert report.recommend_enable is False
    rep = report.profiles["child_relaxed"]
    assert rep.recommend_enable is False
    assert rep.recommended_params is None
    assert any(r.startswith("insufficient_complete_samples:") for r in rep.failure_reasons)
    assert any(r.startswith("insufficient_incomplete_samples:") for r in rep.failure_reasons)


def test_hard_gate_enforces_strict_below_five_percent_false_interrupt_rate() -> None:
    # Exactly 1/20 = 0.05 false interrupt rate MUST FAIL (requirement: < 0.05, not <= 0.05)
    samples = _build_profile_samples(
        "standard",
        complete_scores=[0.80] * 20,
        incomplete_scores=[0.99] + [0.10] * 19,
    )
    report = tc.run_calibration(samples, detector=_tag_scorer)
    assert report.recommend_enable is False
    rep = report.profiles["standard"]
    assert rep.recommend_enable is False
    assert any(r.startswith("false_interrupt_rate_exceeds_limit:") for r in rep.failure_reasons)

    # 1/25 = 0.04 < 0.05 MUST PASS
    samples_ok = _build_profile_samples(
        "standard",
        complete_scores=[0.80] * 25,
        incomplete_scores=[0.99] + [0.10] * 24,
    )
    report_ok = tc.run_calibration(samples_ok, detector=_tag_scorer)
    assert report_ok.recommend_enable is True
    assert report_ok.profiles["standard"].best_candidate is not None
    assert report_ok.profiles["standard"].best_candidate.false_interrupt_rate == pytest.approx(0.04)


def test_max_wait_ms_grid_resolves_long_thinking_pause_timeouts() -> None:
    # Child pauses for 2100 ms mid-thought: max_wait_ms=1800 cuts them off (timeout false interrupt),
    # while max_wait_ms=2500 lets them resume cleanly!
    samples = _build_profile_samples(
        "child_relaxed",
        complete_scores=[0.85] * 25,
        incomplete_scores=[0.20] * 25,
        incomplete_pause_ms=2100.0,
    )
    report = tc.run_calibration(
        samples,
        detector=_tag_scorer,
        threshold_grid=(0.50, 0.70),
        max_wait_grids_ms={"child_relaxed": (1800, 2500)},
    )
    assert report.recommend_enable is True
    rep = report.profiles["child_relaxed"]
    assert rep.recommended_params is not None
    assert rep.recommended_params["max_wait_ms"] == 2500

    pt_short = next(pt for pt in rep.grid if pt.max_wait_ms == 1800 and pt.complete_threshold == 0.50)
    assert pt_short.false_interrupt_rate == 1.0
    assert pt_short.passes_gate is False


def test_hard_gate_rejects_p95_extra_wait_over_budget() -> None:
    # 10% of complete turns miss the threshold -> P95 extra_wait = max_wait_ms - min_silence_ms = 800 ms,
    # which exceeds a tight 500 ms P95 budget.
    samples = _build_profile_samples(
        "standard",
        complete_scores=[0.90] * 18 + [0.10] * 2,
        incomplete_scores=[0.10] * 20,
    )
    tight_gate = tc.AdmissionGateConfig(
        min_complete_samples=20,
        min_incomplete_samples=20,
        p95_extra_wait_budget_ms={"standard": 500.0},
    )
    report = tc.run_calibration(
        samples,
        detector=_tag_scorer,
        threshold_grid=(0.50,),
        max_wait_grids_ms={"standard": (1000,)},
        gate=tight_gate,
    )
    assert report.recommend_enable is False
    rep = report.profiles["standard"]
    assert any(r.startswith("p95_extra_wait_exceeds_budget:") for r in rep.failure_reasons)


def test_hard_gate_rejects_partial_profile_pass_and_empty_dataset() -> None:
    mixed = _build_profile_samples(
        "standard",
        complete_scores=[0.90] * 25,
        incomplete_scores=[0.10] * 25,
    ) + _build_profile_samples(
        "child_relaxed",
        complete_scores=[0.90] * 25,
        incomplete_scores=[0.90] * 25,  # model always fires -> 100% false interrupt
    )
    report = tc.run_calibration(mixed, detector=_tag_scorer)
    assert report.profiles["standard"].recommend_enable is True
    assert report.profiles["child_relaxed"].recommend_enable is False
    assert report.recommend_enable is False
    assert "child_relaxed:failed_gate" in report.failure_reasons

    empty = tc.run_calibration([], detector=_tag_scorer)
    assert empty.recommend_enable is False
    assert "no_samples" in empty.failure_reasons


# ---------------------------------------------------------------------------
# CLI end-to-end (weight-free energy dry-run)
# ---------------------------------------------------------------------------


def test_cli_energy_dry_run_outputs_aggregate_json_and_strict_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clip_dir = tmp_path / "clips"
    (clip_dir / "standard" / "complete").mkdir(parents=True)
    (clip_dir / "standard" / "incomplete").mkdir(parents=True)
    for i in range(4):
        (clip_dir / "standard" / "complete" / f"private_adult_c_{i}.wav").write_bytes(
            _make_wav_bytes(np.concatenate([_tone(0.6), _silence(0.4)]))
        )
        (clip_dir / "standard" / "incomplete" / f"private_adult_i_{i}.wav").write_bytes(
            _make_wav_bytes(_tone(0.8))
        )

    out_json = tmp_path / "report.json"
    rc = cli.main(
        [
            "--input-dir",
            str(clip_dir),
            "--scorer",
            "energy",
            "--min-samples-per-label",
            "20",
            "--json-out",
            str(out_json),
            "--strict-exit",
        ]
    )
    assert rc == 2  # insufficient samples (4 < 20) -> recommend_enable=False -> strict exit 2
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["recommend_enable"] is False
    assert parsed["privacy"]["raw_audio_persisted"] is False
    assert "private_adult_" not in out_json.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "Privacy reminder" in captured.err


# ---------------------------------------------------------------------------
# Real ONNX model integration (skipped when weights are absent)
# ---------------------------------------------------------------------------

_REAL_MODEL = Path(os.environ.get(td.TURN_MODEL_ENV, str(td.DEFAULT_MODEL_PATH)))


@pytest.mark.skipif(not _REAL_MODEL.is_file(), reason="Smart Turn weights not installed")
def test_real_onnx_calibrator_runs_in_memory_and_enforces_gate() -> None:
    detector, info = tc.resolve_calibrator_detector(model_path=_REAL_MODEL)
    assert info["backend"] == "smart_turn_onnx"
    assert info["weights_loaded"] is True

    samples = [
        tc.CalibrationSample("c1", "child_relaxed", "complete", np.concatenate([_tone(1.0), _silence(0.6)])),
        tc.CalibrationSample("i1", "child_relaxed", "incomplete", _tone(1.0)),
    ]
    report = tc.run_calibration(samples, detector=detector, model_info=info)
    assert report.recommend_enable is False  # 1 sample < 20 minimum floor
    assert report.model_info["infer_latency_ms"]["samples"] == 2
    assert report.model_info["infer_latency_ms"]["p50"] >= 0.0
