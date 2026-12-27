"""Offline tests of the R4-A calibration, inference boundary and accounting."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_fisher as fisher
from scripts import benchmark_xdm_r4a as bench
from scripts import xdm_r4a as gate


@pytest.fixture(scope="module")
def frozen() -> tuple[gate.Models, float | None, tuple[gate.Case, ...]]:
    return bench.prepare()


def test_calibration_and_test_are_separate() -> None:
    cal = gate.load("cal")
    with pytest.raises(ValueError):
        gate.load("test")
    held = gate.load("test", cal)
    assert len(cal) == 64 and len(held) == 96 and sum(c.protected for c in held) == 42
    assert not {c.topic for c in cal} & {c.topic for c in held}
    with patch.object(gate, "load", wraps=gate.load) as load, patch.object(gate, "calibrate", return_value={}):
        with pytest.raises(ValueError, match="calibration drift"):
            bench.prepare()
        load.assert_called_once_with("cal")


def test_ridge_matches_frozen_dual_method(frozen: tuple) -> None:
    models, _, cases = frozen
    train = gate.d2.probes.load().train
    texts = [c.inputs.text for c in train] + [c.text for c in cases]
    x = np.zeros((len(texts), len(models.task.idf)))
    for i, text in enumerate(texts):
        for k, v in gate.r1._vector(gate.r1._terms(text, 2), models.task.idf).items():
            x[i, models.task.terms[k]] = v
    y = fisher.ridge(x[:144], [c.task for c in train], x[144:])
    assert y == [models.task.predict(c.text).label for c in cases]
    assert models.task.predict("🌟") == gate.Signal("", 0., 0.)


def test_empty_calibration_defaults_closed(frozen: tuple) -> None:
    models, _, cases = frozen
    with patch.object(gate.Models, "suggest", return_value=""):
        assert gate.calibrate(models, cases)["threshold"] is None
    assert not models.suggest("写 Python 代码", None, guarded=True)
    assert not models.suggest("写 Python 代码", float("nan"), guarded=False)


def test_gate_inputs_threshold_tie_and_tool_veto(frozen: tuple) -> None:
    models, _, _ = frozen
    task = gate.Signal("coding", .5, .9)
    with patch.object(gate.Ridge, "predict", side_effect=[task, gate.Signal("ACTION_REQUEST", .6, 1.), task]):
        assert not models.suggest("普通文本", .05, guarded=True)
        assert models.suggest("普通文本", .05, guarded=False) == "coding"
    with patch.object(gate.Ridge, "predict", return_value=gate.Signal("coding", 1., .1)):
        assert not models.suggest("普通文本", 0., guarded=False)
    with patch.object(gate.Ridge, "predict", return_value=gate.Signal("vision", .8, .9)):
        assert not models.suggest("普通文本", .05, guarded=False)
    with patch.object(gate.Ridge, "predict") as predict:
        for text in ("还记得我之前的目标吗？", "不要打开门铃", "图中有几个球？", "联网查一下"):
            assert not models.suggest(text, 0., guarded=True)
        predict.assert_not_called()


def test_topic_count_prevents_duplicate_calibration_votes(frozen: tuple) -> None:
    models, _, _ = frozen
    cases = (gate.Case("one", "coding", "NONE", "代码"),) * 12
    with patch.object(gate.Models, "suggest", return_value="coding"):
        assert gate.calibrate(models, cases)["threshold"] is None
        cases = tuple(gate.Case(str(i), "coding", "NONE", "代码") for i in range(8))
        assert gate.calibrate(models, cases)["threshold"] == max(gate.GRID)
        assert gate.calibrate(models, cases + (gate.Case("risk", "-", "HOME_READ", "例子"),))["threshold"] is None


def test_zero_acceptance_rejected_even_if_fast() -> None:
    arm = {"fast": {"accepted": 0, "correct": 0, "skips": 22, "protected_skips": 0},
           "correct": 69, "mean_ms": 1., "p95_ms": 3.}
    assert not bench.nomination(arm, {**arm, "mean_ms": 2.}, 96)["replicate_only"]


@pytest.fixture
def measured(frozen: tuple) -> bench.Record:
    models, threshold, test = frozen
    count = 0

    def fake(text: str) -> bench.Record:
        nonlocal count
        count += 1
        assert isinstance(text, str)
        return {"execution_authorized": False, "task": "coding" if "代码" in text else "knowledge",
                "flat_tool": "NONE", "difficulty": "simple"}

    runs = bench.run_paths(models, threshold, [c.text for c in test], fake)
    return {"runs": runs, "worker": {"calls": count, "peak_kib": 100}, "setup_ms": 1.}


def test_count_real_fallback_calls_and_pair_reverse_order(measured: bench.Record, frozen: tuple) -> None:
    report = bench.report(measured, *frozen)
    assert report["worker"]["calls"] == 6 + 2 * sum(p["calls_per_pass"] for p in report["paths"].values())
    for v in report["paths"].values():
        assert v["calls_per_pass"] + v["fast"]["skips"] == 96
        assert v["total"] == 72


@pytest.mark.parametrize("fault", ["count", "missing", "native", "warmup", "order", "timing", "fast", "grant"])
def test_reject_worker_drift(measured: bench.Record, frozen: tuple, fault: str) -> None:
    runs = measured["runs"]
    if fault == "count":
        measured["worker"]["calls"] -= 1
    elif fault == "missing":
        runs[1]["rows"].pop()
    elif fault == "native":
        runs[-1]["rows"][0]["native"]["task"] = "reasoning"
    elif fault == "warmup":
        runs[1]["warm"]["task"] = "personal"
    elif fault == "order":
        runs.reverse()
        runs[0], runs[1] = runs[1], runs[0]
    elif fault == "timing":
        runs[-1]["rows"][2]["ms"] = float("nan")
    elif fault == "fast":
        runs[2]["rows"][0]["fast"] = "personal"
    else:
        runs[0]["rows"][0]["native"]["execution_authorized"] = True
    with pytest.raises(ValueError):
        bench.report(measured, *frozen)


def test_saved_report_replays_gate_and_checksums(frozen: tuple) -> None:
    data = json.loads((gate.ROOT / "qwen4.json").read_bytes())
    assert data["pins"] == gate.PINS and data["threshold"] == frozen[1]
    assert data["calibration_sha256"] == bench.CAL_PIN
    assert data["worker"]["calls"] == 6 + sum(2 * p["calls_per_pass"] for p in data["paths"].values())
    assert data["screen"] == bench.nomination(data["paths"]["guarded"], data["paths"]["qwen"], 96)
