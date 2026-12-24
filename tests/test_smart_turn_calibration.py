"""Tests for Smart Turn household dataset capture and threshold sweep gate."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.asr import encode_float32_to_wav_bytes
from server.turn_calibration import (
    load_manifest,
    save_labelled_sample,
    summarize_dataset,
    sweep_thresholds,
)


def _sine_wav(duration_s: float = 1.0) -> bytes:
    t = np.linspace(0, duration_s, int(duration_s * 16000), endpoint=False, dtype=np.float32)
    return encode_float32_to_wav_bytes(0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32))


def test_save_labelled_sample_and_summary(tmp_path: Path) -> None:
    rec = save_labelled_sample(
        _sine_wav(1.2),
        label="incomplete",
        profile="child_relaxed",
        speaker_note="mid-thought pause",
        dataset_dir=tmp_path,
    )
    assert rec["label"] == "incomplete"
    assert rec["profile"] == "child_relaxed"
    assert (tmp_path / rec["file"]).is_file()

    rows = load_manifest(tmp_path)
    assert len(rows) == 1
    summary = summarize_dataset(tmp_path, min_per_class=10)
    assert summary["total_samples"] == 1
    assert summary["by_profile"]["child_relaxed"]["incomplete"] == 1
    assert summary["by_profile"]["child_relaxed"]["ready_for_sweep"] is False

    with pytest.raises(ValueError):
        save_labelled_sample(_sine_wav(1.0), label="bad_label", dataset_dir=tmp_path)
    with pytest.raises(ValueError):
        save_labelled_sample(_sine_wav(0.1), label="complete", dataset_dir=tmp_path)


def test_sweep_thresholds_pass_and_hold_gates() -> None:
    # 20 complete (p >= 0.85) + 20 incomplete (19 at p <= 0.60, 1 at 0.72 -> 1/20 = 5% at thr=0.70)
    rows = (
        [{"profile": "child_relaxed", "label": "complete", "p_complete": 0.90} for _ in range(20)]
        + [{"profile": "child_relaxed", "label": "incomplete", "p_complete": 0.55} for _ in range(19)]
        + [{"profile": "child_relaxed", "label": "incomplete", "p_complete": 0.72}]
    )
    res = sweep_thresholds(rows, max_false_cut_rate=0.05, min_complete_recall=0.80, min_per_class=10)
    child = res["by_profile"]["child_relaxed"]
    assert child["status"] == "PASS"
    assert child["recommended"]["threshold"] == 0.60
    assert child["recommended"]["false_cuts"] == 1
    assert child["recommended"]["incomplete_total"] == 20

    # Other profiles have 0 samples -> HOLD with insufficient_samples
    assert res["by_profile"]["standard"]["status"] == "HOLD"
    assert "insufficient_samples" in res["by_profile"]["standard"]["reason"]

    # When incomplete clips all score 0.98, no threshold meets <= 5% false-cut gate -> HOLD
    bad_rows = (
        [{"profile": "standard", "label": "complete", "p_complete": 0.99} for _ in range(10)]
        + [{"profile": "standard", "label": "incomplete", "p_complete": 0.98} for _ in range(10)]
    )
    res_bad = sweep_thresholds(bad_rows, max_false_cut_rate=0.05, min_per_class=10)
    assert res_bad["by_profile"]["standard"]["status"] == "HOLD"
    assert "no_threshold_meets_false_cut_gate" in res_bad["by_profile"]["standard"]["reason"]


def test_parent_smart_turn_endpoints(tmp_path: Path, monkeypatch) -> None:
    import server.turn_calibration as tc
    from server.app import app

    monkeypatch.setattr(tc, "DEFAULT_DATASET_DIR", tmp_path)
    # Keep default arg bound to tmp_path for endpoint helpers
    orig_save = tc.save_labelled_sample
    orig_sum = tc.summarize_dataset
    monkeypatch.setattr(tc, "save_labelled_sample", lambda *a, **kw: orig_save(*a, dataset_dir=tmp_path, **kw))
    monkeypatch.setattr(tc, "summarize_dataset", lambda *a, **kw: orig_sum(dataset_dir=tmp_path, **kw))

    from tests.conftest import parent_headers

    with TestClient(app, headers=parent_headers()) as client:
        r0 = client.get("/api/parent/smart_turn/summary")
        assert r0.status_code == 200
        assert r0.json()["total_samples"] == 0

        r1 = client.post(
            "/api/parent/smart_turn/samples",
            json={
                "audio_b64": base64.b64encode(_sine_wav(1.1)).decode("ascii"),
                "label": "complete",
                "profile": "child_relaxed",
                "speaker_note": "测试完整句",
            },
        )
        assert r1.status_code == 200
        body = r1.json()
        assert body["ok"] is True
        assert body["sample"]["label"] == "complete"
        assert body["summary"]["total_samples"] == 1
