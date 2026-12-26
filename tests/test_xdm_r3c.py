"""Development-only multi-tap scan. No network, weights or native runtime needed."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3c as scan
from scripts.benchmark_xdm_r3c import r3


@pytest.fixture(scope="module")
def corpus() -> scan.Corpus:
    return scan.load()


def test_only_dev_and_train(corpus: scan.Corpus, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cases = scan.v2.load_cases()
    assert len(corpus.texts) == 216
    assert {c.inputs.text for c in cases if c.split == "test"}.isdisjoint(corpus.texts)
    assert corpus.texts[:180] == [c.inputs.text for split in ("train", "dev") for c in cases if c.split == split]
    assert corpus.rewrites[0].startswith("空桶") and corpus.rewrites[-1].startswith("把水表")
    path = tmp_path / "drift"
    path.write_text("modified")
    monkeypatch.setitem(scan.FROZEN, path, "0" * 64)
    with pytest.raises(ValueError, match="frozen"):
        scan.load()


@pytest.mark.parametrize("fault", ["train", "test", "repeated", "ordering", "missing"])
def test_invalid_split_fails_before_training(corpus: scan.Corpus, fault: str) -> None:
    data = replace(corpus, train=corpus.train.copy(), dev=corpus.dev.copy(), rewrites=corpus.rewrites.copy())
    if fault == "train":
        data.train[0] = data.dev[0]
    elif fault == "test":
        data.dev[0] = replace(data.dev[0], split="test")
    elif fault == "ordering":
        data.dev[0], data.dev[1] = data.dev[1], data.dev[0]
    elif fault == "repeated":
        data.rewrites[0] = "  " + data.train[0].inputs.text
    else:
        data.rewrites.pop()
    with pytest.raises(ValueError):
        scan.score(data, {})


def test_ties_are_not_stability_or_correct_rises(corpus: scan.Corpus) -> None:
    dev = corpus.dev[:3]
    out = scan.metrics(dev, ["reasoning"] * 6, ["", "standard", "hard", "", "simple", "hard"])
    assert out["same_difficulty"] == out["both_difficulty"] == out["rises"] == 1
    assert out["difficulty"] == 2 and out["rewrite_difficulty"] == 1
    assert out["task"] == out["same_task"] == 3
    with pytest.raises(ValueError, match="misaligned"):
        scan.metrics(dev, [], [])


def test_center_and_labels_use_train_only(corpus: scan.Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    matrix = np.vstack([np.eye(144), np.eye(144)[:72]])
    seen = []

    def head(fit: np.ndarray, labels: list[str], held: np.ndarray) -> list[str]:
        assert np.allclose(fit, scan.r2.unit(np.eye(144) - 1 / 144))
        assert np.allclose(held, fit[:72])
        field = ("task", "difficulty")[len(seen) % 2]
        assert labels == [getattr(c, field) for c in corpus.train]
        seen.append(field)
        return [getattr(c, field) for c in corpus.dev] * 2

    monkeypatch.setattr(scan.r2, "linear_head", head)
    out = scan.score(corpus, {"middle": matrix, "final": matrix})
    assert seen == ["task", "difficulty"] * 2
    assert set(out["middle"].values()) == {36}
    assert out["linear_v2"]["difficulty"] == 29


def test_scan_request_is_isolated_and_text_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    layers = scan.LAYERS["muse"]
    profile = r3.native.PROFILES["muse"]
    directory = tmp_path / "models" / profile.directory
    directory.mkdir(parents=True)
    (directory / profile.files[0]).touch()
    with pytest.raises(ValueError, match="extraction"):
        r3.native.sandbox(tmp_path, tmp_path, tmp_path / "models", profile, True, scan=True)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "scan" in cmd and "--clearenv" in cmd and "--unshare-all" in cmd
        assert json.loads(kwargs["input"]) == {"layers": list(layers), "texts": ["甲", "乙", "甲"]}
        assert kwargs["check"] and kwargs["stdout"] == subprocess.PIPE
        return subprocess.CompletedProcess(cmd, 0, stdout="{}")

    monkeypatch.setattr(r3.native, "build", lambda *_: None)
    monkeypatch.setattr(r3.subprocess, "run", run)
    assert set(r3.extract(tmp_path, "muse", ["甲", "乙"], layers=layers)) == {"elapsed_s"}


def test_every_layer_is_checked_and_replay_excluded() -> None:
    report = json.loads(r3.native.SOURCE.with_name("cpu_audit.json").read_text())["models"]["qwen4"]
    shape = report.pop("prefill")
    taps = scan.LAYERS["qwen4"]
    vector = np.arange(shape["tap_width"], dtype=float)
    row = {f"layer_{i}": vector + i for i in taps if i != 20}
    row.update(tokens=6, ms=1, middle=vector + 20, final=-vector, read_us=3)
    control = dict(row, read_us=999)
    report.update(elapsed_s=1, extract={"tap_index": 20, "rows": [row, control], "peak_rss_kib": 32})
    features, stats = r3.unpack("qwen4", report, 1, layers=taps)
    assert len(features) == 10 and stats["read_p95_us"] == 3
    assert features["layer_36"].shape == (1, shape["tap_width"])
    control["layer_36"] = vector
    with pytest.raises(ValueError, match="reset"):
        r3.unpack("qwen4", report, 1, layers=taps)
    del control["layer_36"]
    with pytest.raises(ValueError, match="unexpected scan"):
        r3.unpack("qwen4", report, 1, layers=taps)


def test_shallow_selection_is_ordered_and_fail_closed() -> None:
    mid = dict.fromkeys(scan.SCREEN, 32)
    mid.update(task=33, rises=33)
    rows = {"middle": mid, "final": dict(mid, difficulty=33, task=32),
            "linear_v2": dict(mid, task=26, difficulty=29, rises=30)}
    rows.update({f"layer_{i}": dict.fromkeys(scan.SCREEN, 36) for i in scan.LAYERS["qwen4"]})
    rows["layer_4"] = {k: v - 1 for k, v in mid.items()}
    assert scan.screen("qwen4", rows) == 4
    for field in scan.SCREEN:
        rows["layer_4"][field] -= 1
        assert scan.screen("qwen4", rows) == 8
        rows["layer_4"][field] += 1
    for i in (4, 8, 12, 16):
        rows[f"layer_{i}"]["same_difficulty"] = 0
    assert scan.screen("qwen4", rows) is None
    rows["final"]["rises"] -= 1
    with pytest.raises(ValueError, match="anchor"):
        scan.screen("qwen4", rows)


@pytest.mark.parametrize("name", scan.LAYERS)
def test_published_curves(name: str, corpus: scan.Corpus) -> None:
    result = json.loads((scan.ROOT / f"{name}.json").read_text())
    assert result["model"] == name and result["split"] == "dev" and result["benchmark"] == "xdm-r3c1"
    assert result["sha256"] == {str(p.relative_to(scan.v2.ROOT)): h for p, h in scan.FROZEN.items()}
    layers = scan.LAYERS[name]
    stats = result["extraction"]
    assert result["layers"] == list(layers) and stats["tap_index"] == layers[4]
    assert stats["rows"] == len(corpus.texts) and 0 < stats["read_p50_us"] <= stats["read_p95_us"]
    keys = ["middle" if i == layers[4] else f"layer_{i}" for i in layers] + ["final"]
    assert set(stats["replay_max_abs"]) == set(keys)
    assert all(0 <= v <= r3.native.REPLAY_TOLERANCE for v in stats["replay_max_abs"].values())
    reports = result["reports"]
    assert list(reports) == ["linear_v2", *keys]
    assert reports["linear_v2"] == scan.score(corpus, {})["linear_v2"]
    assert scan.screen(name, reports) == result["shallow_candidate"]
    for row in reports.values():
        assert set(row) == set(reports["linear_v2"])
        assert all(0 <= x <= 36 for x in row.values())
        for field in ("task", "difficulty"):
            a, b = row[field], row[f"rewrite_{field}"]
            both, same = row[f"both_{field}"], row[f"same_{field}"]
            assert a + b - 36 <= both <= min(a, b)
            assert both <= same <= 36 - a - b + 2 * both
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert not any(t in encoded for t in corpus.texts)
    assert not any(k in encoded for k in ("logits", "budget", "vectors", "test"))
