"""Offline fault injection for the D2C loader ablation; no GGUF, system cache or GPU required."""

from __future__ import annotations

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3d2c as d


@pytest.fixture
def arm() -> d.Record:
    truth = d.d2.corpus()[3]
    decisions = [{"execution_authorized": False, **dict.fromkeys(d.d2.HEADS, ""),
                  "scores": {"task": [0.] * 6, "difficulty": [0.] * 3, "flat_tool": [0.] * 7}} for _ in range(122)]
    for key, correct in zip(d.d2.HEADS, (61, 64, 46), strict=True):
        start = 73 if key == "flat_tool" else 1
        for i in range(correct):
            decisions[start + i][key] = truth[key][i]
    decisions[-1] = deepcopy(decisions[1])
    rows = [{"feature": "a" * 64, "tokens": 16, "ms": 1.} for _ in decisions]
    rows[0]["ms"], rows[-1]["ms"] = 1000., 2000.
    return {"weights": {"token_embd.weight": 4}, "load_ms": 5., "rows": rows, "decisions": decisions,
            "audit": {k: [{"elements": w * n, "digest": "a" * 64} for n in (2, 16, 36, 2)]
                      for k, w in d.WIDTHS.items()},
            "before": {"minor": 5, "major": 1, "peak_kib": 100},
            "loaded": {"minor": 7, "major": 1, "peak_kib": 200, "main_kib": 0, "ple_kib": 0},
            "after": {"minor": 11, "major": 2, "peak_kib": 300, "main_kib": 100, "ple_kib": 50}}


def test_warmup_replay_and_fault_accounting(arm: d.Record) -> None:
    directory = {**arm["weights"], "blk.16.weight": 12, "blk.40.weight": 5}
    result = d.metrics("select_demand", arm, directory)
    assert result["minor_faults"] == [2, 4] and result["major_faults"] == [0, 1]
    assert result["p50_ms"] == result["p95_ms"] == 1 and result["first_prefill_ms"] == 1000
    assert result["bound_bytes"] == 4 and result["main_kib"] == [0, 100]
    with pytest.raises(ValueError, match="binding"):
        d.metrics("demand", arm, directory)
    arm["weights"]["blk.16.weight"] = 12
    assert d.metrics("default", arm, directory)["bindings"] == 2  # NextN never in the baseline.
    with pytest.raises(ValueError, match="binding"):
        d.metrics("select", arm, directory)


@pytest.mark.parametrize("fault", ["replay", "digest", "shape", "missing", "authorization", "score", "accuracy"])
def test_reject_incomplete_evidence(arm: d.Record, fault: str) -> None:
    truth = d.d2.corpus()[3]
    d.evidence(arm, truth)
    if fault == "replay":
        arm["rows"][-1]["feature"] = "b" * 64
    elif fault == "digest":
        arm["audit"]["ple_embd"][1]["digest"] = "short"
    elif fault == "shape":
        arm["audit"]["l_last-15"][2]["elements"] //= 4
    elif fault == "missing":
        arm["audit"].pop("model.input_embed")
    elif fault == "authorization":
        arm["decisions"][3]["execution_authorized"] = True
    elif fault == "score":
        arm["decisions"][8]["scores"]["difficulty"][2] = float("nan")
    else:
        arm["decisions"][80]["flat_tool"] = ""
    with pytest.raises(ValueError):
        d.evidence(arm, truth)


@pytest.mark.parametrize("fault", ["score", "feature", "audit", "missing_mode", "counter", "time"])
def test_same_accuracy_is_not_parity(arm: d.Record, fault: str) -> None:
    prior = json.loads((d.d2.ROOT / "qwen4.json").read_bytes())
    runs = {mode: deepcopy(arm) for mode in d.MODES}
    raw = {"tensors": [{"name": "token_embd.weight", "bytes": 4}]}
    with patch.object(d.inventory, "summarize", return_value=prior["inventory"]):
        assert len(d.report(runs, raw)["arms"]) == 4
        data = runs["select"]
        if fault == "score":
            data["decisions"][8]["scores"]["task"][0] = 1e-12
        elif fault == "feature":
            data["rows"][3]["feature"] = "b" * 64
        elif fault == "audit":
            data["audit"]["result_embd_pooled"][2]["digest"] = "b" * 64
        elif fault == "counter":
            data["after"]["minor"] = 1
        elif fault == "time":
            data["load_ms"] = float("inf")
        else:
            runs.pop("demand")
        with pytest.raises(ValueError):
            d.report(runs, raw)


def test_reject_foreign_shards_and_heads(tmp_path: Path) -> None:
    bundle = tmp_path / "heads"
    bundle.write_bytes(b"test")
    pin = hashlib.sha256(bundle.read_bytes()).hexdigest()
    with patch.object(subprocess, "check_output", return_value="wrong\nwrong\n") as check:
        with pytest.raises(ValueError, match="head"):
            d.verify([], bundle, "0" * 64)
        check.assert_not_called()
        with pytest.raises(ValueError, match="model"):
            d.verify([], bundle, pin)


@pytest.mark.parametrize("mode", d.MODES)
def test_independent_switches(mode: str) -> None:
    base = ["--clearenv", "--chdir", "/"]
    with patch.object(subprocess, "check_output", return_value="{}") as check:
        d.run_arm(base, mode)
        command = check.call_args.args[0]
        assert "XDM_PREFIX_16" in command and len(base) == 3
        assert ("XDM_D2C_DEMAND" in command) == ("demand" in mode)
        assert ("XDM_D2C_SKIP" in command) == ("select" in mode)
        assert len(json.loads(check.call_args.kwargs["input"])["texts"]) == 122


def test_checked_report_matches_prior_inventory() -> None:
    result = json.loads((d.ROOT / "qwen4.json").read_bytes())
    prior = json.loads((d.d2.ROOT / "qwen4.json").read_bytes())
    assert result["heads_sha256"] == prior["heads_sha256"] and result["shards_sha256"] == d.d2.SHARDS
    assert result["rejected_d2a"] == prior["rejected"] and result["audit_widths"] == d.WIDTHS
    assert result["correct"] == {k: v["correct"] for k, v in prior["decisions"].items()}
    assert d.DIGEST.fullmatch(result["paired_sha256"]) and list(result["arms"]) == list(d.MODES)
    inv = prior["inventory"]
    for name, row in result["arms"].items():
        if "SKIP" in d.MODES[name]:
            assert row["bound_bytes"] == inv["keep_bytes"] and row["bindings"] == inv["scheduled_sources"]
        else:
            assert row["bound_bytes"] == inv["total_bytes"] - inv["groups"]["nextn"]["bytes"]
            assert row["bindings"] == inv["total_tensors"] - inv["groups"]["nextn"]["tensors"]
