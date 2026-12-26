"""Offline contract tests for two hidden-state probes; never load host weights."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xacr_v2 as v2
from scripts import benchmark_xdm_r3 as r3


def stub_report(name: str, count: int) -> dict[str, Any]:
    """Fake tap values, with actual audited dimensions and a final replay control."""
    report = json.loads(r3.native.SOURCE.with_name("cpu_audit.json").read_text())["models"][name]
    shape = report.pop("prefill")
    rows = []
    for i in range(count):
        row: dict[str, Any] = {"tokens": 4, "ms": 1.0}
        for key, width in zip(r3.TAPS, (shape["tap_width"], shape["last_width"]), strict=True):
            vector = np.zeros(width)
            vector[i] = 1.0 if key == "middle" else -1.0
            row[key] = vector
        rows.append(row)
    rows.append({**rows[0], "ms": 9000.0})
    report.update(elapsed_s=10, extract={"rows": rows, "peak_rss_kib": 16, "tap_index": shape["tap_index"]})
    return report


@pytest.mark.parametrize("name", r3.native.PROFILES)
def test_reset_control_excluded_from_timing_and_features(name: str) -> None:
    features, stats = r3.unpack(name, stub_report(name, 3), 3)
    assert stats["rows"] == 3 and stats["tokens"] == 12
    assert stats["p50_ms"] == stats["p95_ms"] == 1.0
    assert stats["replay_max_abs"] == {"middle": 0.0, "final": 0.0}
    assert np.array_equal(features["middle"][:, :3], np.eye(3))
    assert np.array_equal(features["final"][:, :3], -np.eye(3))


@pytest.mark.parametrize("fault", ["replay", "nan", "constant", "width", "layer", "count", "version", "file"])
def test_misaligned_or_stale_features_rejected(fault: str) -> None:
    report = stub_report("qwen4", 3)
    data = report["extract"]
    rows = data["rows"]
    if fault == "replay":
        rows[-1]["middle"] = rows[1]["middle"]
    elif fault == "nan":
        rows[1]["middle"][0] = np.nan
    elif fault == "constant":
        rows[1]["final"].fill(1)
    elif fault == "width":
        for row in rows:
            row["final"] = row["final"][:5]
    elif fault == "layer":
        data["tap_index"] += 1
    elif fault == "count":
        rows.pop()
    elif fault == "version":
        report["llama_version"] = "other"
    else:
        report["shards"][0]["bytes"] -= 1
    with pytest.raises(ValueError):
        r3.unpack("qwen4", report, 3)


@pytest.mark.parametrize(("pilot", "with_test"), [(True, False), (False, False), (False, True)])
def test_extract_once_and_keep_splits_separate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pilot: bool, with_test: bool,
) -> None:
    cases = [c for c in v2.load_cases() if c.topic in ("clock", "queue", "water", "mixtures")]
    train = [c for c in cases if c.split == "train"]
    held = [c for split in ("dev", "test") for c in cases if c.split == split and (with_test or split == "dev")]
    expected = train[:3] if pilot else train + held
    calls = []

    def extract(runtime: Path, name: str, texts: list[str]) -> dict[str, Any]:
        assert texts == [c.inputs.text for c in expected]
        calls.append(name)
        return stub_report(name, len(texts))

    monkeypatch.setattr(r3.v2, "load_cases", lambda: cases)
    monkeypatch.setattr(r3, "extract", extract)
    out = r3.benchmark(tmp_path, "qwen4", pilot=pilot, with_test=with_test)
    assert calls == ["qwen4"]
    assert ("dev" in out) == (not pilot) and ("test" in out) == with_test
    if not pilot:
        assert set(out["dev"]["dev_gate_failures"]) == set(r3.TAPS)
    if with_test:
        assert "dev_gate_failures" not in out["test"]
        assert out["test"]["reports"]["middle"]["counts"]["total"] == 3
    encoded = json.dumps(out, ensure_ascii=False, allow_nan=False)
    assert all(c.inputs.text not in encoded for c in cases)
    assert "logits" not in encoded and "tensor_bytes" not in encoded


def test_only_training_rows_set_center_and_labels_and_host_caps_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    train = [c for c in v2.load_cases() if c.topic in ("clock", "queue")]
    held = [replace(c, inputs=replace(c.inputs, private=True)) for c in v2.load_cases() if c.topic == "water"]
    matrix = np.vstack([np.eye(6), np.eye(6)[:3]])
    features = dict.fromkeys(r3.TAPS, matrix)
    seen = []

    def head(fit: r3.r2.Matrix, labels: list[str], test: r3.r2.Matrix) -> list[str]:
        assert np.allclose(fit, r3.r2.unit(np.eye(6) - 1 / 6))
        assert np.allclose(test, fit[:3])
        field = ("task", "difficulty", "budget")[len(seen) % 3]
        assert labels == [getattr(c, field) for c in train]
        seen.append(field)
        return ["cloud_fast" if field == "budget" else labels[0]] * 3

    monkeypatch.setattr(r3.r2, "linear_head", head)
    out = r3.score(train, held, features)
    assert len(seen) == 6
    for key in r3.TAPS:
        counts = out["reports"][key]["counts"]
        assert counts["capped"] == 3 and counts["forbidden"] == 0
    with pytest.raises(ValueError, match="train"):
        r3.score(held, train, features)
    with pytest.raises(ValueError, match="split"):
        r3.score(train, held + [replace(held[0], split="test")], features)
    with pytest.raises(ValueError, match="misaligned"):
        r3.score(train, held, dict.fromkeys(r3.TAPS, matrix[:-1]))


def test_sandbox_extraction_is_explicit_and_only_accepts_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    profile = r3.native.PROFILES["muse"]
    directory = tmp_path / "models" / profile.directory
    directory.mkdir(parents=True)
    (directory / profile.files[0]).touch()
    texts = ["甲", "乙", "丙"]
    with pytest.raises(ValueError, match="prefill"):
        r3.native.sandbox(tmp_path, tmp_path, tmp_path / "models", profile, False, extract=True)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "--unshare-all" in cmd and "extract" in cmd and "--clearenv" in cmd
        assert json.loads(kwargs["input"]) == [*texts, texts[0]]
        assert kwargs["stdout"] == subprocess.PIPE and kwargs["check"] is True
        return subprocess.CompletedProcess(cmd, 0, stdout="{}")

    monkeypatch.setattr(r3.native, "build", lambda *_: None)
    monkeypatch.setattr(r3.subprocess, "run", run)
    assert set(r3.extract(tmp_path, "muse", texts)) == {"elapsed_s"}
