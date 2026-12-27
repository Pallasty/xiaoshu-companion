"""D1 CPU graph evidence, without loading models, building llama.cpp or connecting to services."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3d1 as d1


def trace() -> dict[str, Any]:
    return {"rows": [dict(tokens=n, full=d1.FULL.copy(), prefix=d1.PREFIX.copy(),
                          **dict.fromkeys(d1.ERRORS, 0.0)) for n in (2, 16, 36, 2)], "replay_max_abs": 0.0}


@pytest.mark.parametrize("fault", ["late_layer", "output", "nextn", "missing", "order", "control", "replay"])
def test_trace_rejects_wrong_graph_or_replay(fault: str) -> None:
    raw = trace()
    row = raw["rows"][-1]
    if fault == "late_layer":
        row["prefix"].insert(-1, "l_last-16")
    elif fault == "output":
        row["prefix"].append("result_output")
    elif fault == "nextn":
        row["prefix"].insert(-1, "h_nextn")
    elif fault == "missing":
        row["prefix"].pop(7)
    elif fault == "order":
        row["full"].reverse()
    elif fault == "control":
        row["full"].pop()
    else:
        row["tokens"] += 1
    with pytest.raises(ValueError):
        d1.trace_summary(raw)


@pytest.mark.parametrize("field", [*d1.ERRORS, "replay_max_abs"])
def test_no_averaging_away_mismatch(field: str) -> None:
    for bad in (1.1e-5, float("nan"), float("inf"), -1):
        raw = trace()
        target = raw if field == "replay_max_abs" else raw["rows"][1]
        target[field] = bad
        with pytest.raises(ValueError, match="numerical"):
            d1.trace_summary(raw)


def batch() -> dict[str, Any]:
    return {"mode": "prefix", "peak_rss_kib": 50,
            "rows": [{"tokens": n, "feature": [n] + [0.0] * 2047, "ms": ms}
                     for n, ms in [(5, 1000), (5, 1), (8, 3), (5, 2000)]]}


def test_timing_excludes_warmup_and_replay() -> None:
    features, tokens, times, stats = d1.unpack(batch(), "prefix", 2)
    assert features[:, 0].tolist() == tokens == [5, 8]
    assert times == [1, 3]
    assert stats == {"p50_ms": 2, "p95_ms": 2.9, "peak_rss_kib": 50, "replay_max_abs": 0}


@pytest.mark.parametrize("fault", ["mode", "rss", "tokens", "width", "replay", "warmup", "nonfinite", "timing"])
def test_reject_bad_extraction(fault: str) -> None:
    data = batch()
    rows = data["rows"]
    if fault == "mode":
        data["mode"] = "full"
    elif fault == "rss":
        data["peak_rss_kib"] = 0
    elif fault == "tokens":
        rows[1]["tokens"] = 6
    elif fault == "width":
        for row in rows:
            row["feature"].pop()
    elif fault == "replay":
        rows[-1]["feature"][0] += 0.01
    elif fault == "warmup":
        rows[0]["feature"][0] += 0.01
    elif fault == "nonfinite":
        rows[2]["feature"][0] = float("nan")
    else:
        rows[2]["ms"] = float("inf")
    with pytest.raises(ValueError):
        d1.unpack(data, "prefix", 2)


def test_decisions_fit_once_and_reject_equal_accuracy_swaps(monkeypatch: pytest.MonkeyPatch) -> None:
    full = np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.]])
    prefix = full[::-1].copy()
    prefix[:2] = np.nan  # These rows must not enter centering or training.
    calls = []

    def fake(fit: np.ndarray, labels: list[str], held: np.ndarray) -> list[str]:
        assert labels == ["a", "b"] and np.isfinite(fit).all()
        np.testing.assert_allclose(held, fit[[1, 0, 1, 0]])
        calls.append(len(fit))
        return ["a", "b", "b", "a"]  # both 1/2, yet both decisions differ

    monkeypatch.setattr(d1.probes.r2, "linear_head", fake)
    with pytest.raises(ValueError, match="diverged"):
        d1.decisions(full, prefix, ["a", "b"], ["a", "a"])
    assert calls == [2]


def test_published_evidence() -> None:
    report = json.loads((d1.ROOT / "qwen4.json").read_text())
    assert report["benchmark"] == "xdm-r3d1" and report["model"] == "qwen4" and report["threads"] == 16
    assert report["patch_sha256"] == hashlib.sha256((d1.ROOT / "prefix.patch").read_bytes()).hexdigest()
    assert report["corpus_sha256"] == [d1.probes.scan.FROZEN[d1.probes.v2.CORPUS], d1.probes.DIGEST, d1.tools.DIGEST]
    summary = report["trace"]
    raw = {"rows": [dict(row, full=summary["full"], prefix=summary["prefix"]) for row in summary["samples"]],
           "replay_max_abs": summary["replay_max_abs"]}
    assert d1.trace_summary(raw) == summary
    assert not any(t in json.dumps(report, ensure_ascii=False) for t in d1.PROMPTS)
    assert '"feature"' not in json.dumps(report)
    for name, base in (("c1+", d1.probes.ROOT), ("c2+", d1.tools.ROOT)):
        previous = json.loads((base / "qwen4.json").read_text())
        run = report["runs"][name]
        for key in ("rows", "tokens"):
            assert run[key] == previous["extraction"][key]
        d1.check_error(run["feature_max_abs"])
        for mode in ("full", "prefix"):
            d1.check_error(run[mode]["replay_max_abs"])
            assert 0 < run[mode]["p50_ms"] <= run[mode]["p95_ms"]
            assert 0 < run[mode]["peak_rss_kib"] <= report["combined"][mode]["peak_rss_kib"]
        reference = previous["reports"]["layer_16"]
        if name == "c1+":
            for field in ("task", "difficulty"):
                total = reference[field] + reference["rewrite_" + field]
                assert report["decisions"][field] == {"held": 72, "matched": 72, "correct": total}
        else:
            assert report["decisions"]["flat_tool"] == {"held": 48, "matched": 48, "correct": reference["flat"]["correct"]}
