"""Check D2 contracts without host weights, native libraries, services or network."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3d2 as d2


def test_export_reference_matches_existing_classifier() -> None:
    rng = np.random.default_rng(12)
    train, held = rng.normal(size=(12, 2048)), rng.normal(size=(5, 2048))
    labels = ["z", "x", "y"] * 4
    head = json.loads(json.dumps(d2.fit_head(train, labels)))
    assert head["labels"] == ["x", "y", "z"]
    scores, predicted = d2.reference(head, held)
    ref = d2.probes.predict([f"train{i}" for i in range(12)], labels, [f"test{i}" for i in range(5)],
                            {"probe": np.concatenate((train, held))})
    assert scores.shape == (5, 3) and predicted == ref["probe"]
    head["weights"] = [[0] * 2048] * 3
    assert d2.reference(head, held)[1] == [""] * 5


def test_export_train_only_and_never_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs, tests, labels, _ = d2.corpus()
    assert len(inputs) == 208 and len(tests) == 120 and not set(inputs) & set(tests)
    features = np.random.default_rng(3).normal(size=(208, 2048))

    def extract(cpu: Path, models: Path, texts: list[str]) -> np.ndarray:
        assert texts == inputs
        return features

    def fit(mat: np.ndarray, classes: list[str]) -> dict[str, Any]:
        key = next(k for k in labels if labels[k] == classes)
        assert np.array_equal(mat, features[144:] if key == "flat_tool" else features[:144])
        return {"labels": sorted(set(classes))}

    monkeypatch.setattr(d2, "extract", extract)
    monkeypatch.setattr(d2, "fit_head", fit)
    path = tmp_path / "heads.json"
    digest = d2.export(tmp_path, tmp_path, path, d2.SHARDS)
    assert len(digest) == 64 and json.loads(path.read_text())["shards"] == d2.SHARDS
    with pytest.raises(FileExistsError):
        d2.export(tmp_path, tmp_path, path, d2.SHARDS)


def test_sandbox_separates_pin_and_readonly_artifact(tmp_path: Path) -> None:
    folder = tmp_path / d2.d1.PROFILE.directory
    folder.mkdir()
    for f in d2.d1.PROFILE.files:
        (folder / f).touch()
    p = tmp_path / "heads.json"
    p.touch()
    with pytest.raises(ValueError, match="pin"):
        d2.command(tmp_path, tmp_path, p, "bad")
    cmd = d2.command(tmp_path, tmp_path, p, "f" * 64)
    start = cmd.index(str(p)) - 1
    assert cmd[start:start+6] == ["--ro-bind", str(p), "/heads.json", "--setenv", "XDM_HEAD_SHA256", "f" * 64]
    assert "--unshare-all" in cmd and "--bind" not in cmd and "--clearenv" in cmd


@pytest.mark.parametrize("fault", [{"scores": {}}, {"execution_authorized": True}, {"feature": []}])
def test_default_output_rejects_extra_data_or_authority(monkeypatch: pytest.MonkeyPatch, fault: dict[str, Any]) -> None:
    row = {**dict.fromkeys(d2.HEADS, ""), "execution_authorized": False, **fault}
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, json.dumps([row])))
    with pytest.raises(ValueError, match="unauthorized"):
        d2.predict([], ["test"])


@pytest.mark.parametrize("fault", ["replay", "swap", "score", "nan", "accuracy"])
def test_native_comparison_rejects_mismatches(fault: str) -> None:
    truth = d2.corpus()[3]
    expected = {}
    for k, n in zip(d2.HEADS, (61, 64, 46), strict=True):
        y = [""] * 120
        start = 72 if k == "flat_tool" else 0
        y[start:start+n] = truth[k][:n]
        expected[k] = np.ones((120, 2)), y
    rows = [{**{k: y[i] for k, (_, y) in expected.items()}, "scores": {k: [1., 1.] for k in d2.HEADS}}
            for i in [*range(120), 0]]
    assert d2.compare(expected, rows, truth)["task"]["correct"] == 61
    if fault == "replay":
        rows.pop()
    elif fault == "swap":
        rows[8]["difficulty"] = "other"
    elif fault == "accuracy":
        truth["task"][0] = "other"
    else:
        rows[2]["scores"]["task"][0] = 1.001 if fault == "score" else float("nan")
    with pytest.raises(ValueError):
        d2.compare(expected, rows, truth)


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    names = list(d2.inventory.GLOBAL) + [f"blk.{i}.weight" for i in range(41)]
    entries = [{"name": name, "type": "q", "shard": 1 if name != "per_layer_token_embd.weight" else 2,
                "offset": i + 10, "bytes": 1} for i, name in enumerate(names)]
    shards = [{"bytes": 60, "tensors": {"q": n}, "tensor_bytes": {"q": n}} for n in (46, 1)]
    monkeypatch.setattr(d2.native, "SOURCE", tmp_path / "input.cpp")
    (tmp_path / "cpu_audit.json").write_text(json.dumps({"models": {"qwen4": {"shards": shards}}}))
    return {"shards": shards, "tensors": entries,
            "sources": ["token_embd.weight", "per_layer_token_embd.weight", *[f"blk.{i}.weight" for i in range(16)]]}


@pytest.mark.parametrize("fault", ["missing_ple", "suffix", "overlap", "bounds", "duplicate", "unknown", "shard"])
def test_inventory_requires_exact_source_and_storage_coverage(directory: dict[str, Any], fault: str) -> None:
    assert d2.inventory.summarize(directory)["keep_bytes"] == 18
    entries = directory["tensors"]
    if fault == "missing_ple":
        directory["sources"].remove("per_layer_token_embd.weight")
    elif fault == "suffix":
        directory["sources"].append("blk.16.weight")
    elif fault == "overlap":
        entries[-1]["offset"] = entries[-2]["offset"]
    elif fault == "bounds":
        entries[-1]["offset"] = 60
    elif fault == "duplicate":
        entries.append(entries[0])
    elif fault == "unknown":
        entries.append({"name": "mystery"})
    else:
        entries[1]["shard"] = 1
    with pytest.raises(ValueError):
        d2.inventory.summarize(directory)


def test_evidence_conservation_and_coverage() -> None:
    data = json.loads((d2.ROOT / "qwen4.json").read_text())
    assert data["shards_sha256"] == d2.SHARDS and len(data["heads_sha256"]) == 64
    assert set(data["rejected"]) == {"corruption", "layer", "labels", "width", "shard"}
    for head, count, correct in zip(d2.HEADS, (6, 3, 7), (61, 64, 46), strict=True):
        stats = data["decisions"][head]
        assert stats["matched"] == 120 and stats["scores"] == 120 * count
        assert stats["correct"] == correct and 0 <= stats["max_abs"] <= 1e-9
    inv = data["inventory"]
    assert inv["scheduled_sources"] == sum(inv["groups"][k]["tensors"] for k in d2.inventory.KEEP) == 356
    assert inv["total_tensors"] == sum(g["tensors"] for g in inv["groups"].values()) == 912
    assert inv["total_bytes"] == sum(g["bytes"] for g in inv["groups"].values())
    assert inv["keep_bytes"] == sum(s["keep_bytes"] for s in inv["shards"])
    assert inv["total_bytes"] == inv["keep_bytes"] + inv["candidate_excluded_bytes"]
    assert inv["shards"][1]["keep_bytes"] == inv["groups"]["shared_ple"]["bytes"]
