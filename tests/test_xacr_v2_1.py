"""XDM-R3B+ replication contracts, with no access to model weights or services."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xacr_v2_1 as rep
from scripts import benchmark_xdm_r3 as r3


@pytest.fixture(scope="module")
def data() -> rep.Corpus:
    return rep.load()


def test_frozen_inputs_and_pair_denominators(data: rep.Corpus) -> None:
    assert data.train == [c for c in rep.v2.load_cases() if c.split == "train"]
    assert len(data.train) == 144 and len(data.inputs) == 96
    assert Counter(c.budget for c in data.primary) == dict(zip(rep.v2.BUDGETS, (33, 33, 4, 2), strict=True))
    assert all(c.split == "test" for c in data.primary + data.variants)
    assert sum(x.local_only for x in data.inputs) == 45
    report = rep.v2.evaluate(data.primary, rep.v2.fit_probes(data.train)["linear_v2"])
    assert report["counts"]["budget_matches"] == 48
    pairs = report["pairs"]
    assert (pairs["topics"], pairs["length_inverted"], pairs["flat_pairs"], pairs["rise_pairs"]) == (24, 12, 18, 54)


@pytest.mark.parametrize("fault", ["train", "v1_topic", "v2_topic", "lookup_leak", "orphan", "label"])
def test_reject_leakage_and_unpaired_diagnostics(
    fault: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    topics = (rep.ROOT / "topics.tsv").read_text()
    lookup = (rep.ROOT / "lookup.txt").read_text().splitlines()
    if fault == "train":
        topics = topics.replace("test\t", "train\t", 1)
    elif fault == "v1_topic":
        topics = topics.replace("grid_routes", "greeting")
    elif fault == "v2_topic":
        topics = topics.replace("grid_routes", "clock")
    elif fault == "lookup_leak":
        lookup[0] = "  " + rep.v1.load_cases()[0].text + " "
    elif fault == "orphan":
        topics = topics.replace("remainders_alt", "unknown_alt")
    else:
        topics = topics.replace("remainders_alt\treasoning\tlocal_off", "remainders_alt\treasoning\tlocal_on")
    (tmp_path / "topics.tsv").write_text(topics)
    (tmp_path / "lookup.txt").write_text("\n".join(lookup))
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="new test topics|repeated or empty|unpaired variant"):
        rep.load()


def test_replication_matches_original_r3b_without_using_held_labels(data: rep.Corpus) -> None:
    rng = np.random.default_rng(42)
    matrices = {key: rng.normal(size=(240, 16)) for key in r3.TAPS}
    predictions = rep.predict(data, matrices)
    results = rep.evaluate(data, predictions)
    original = r3.score(data.train, data.primary, {k: m[:216] for k, m in matrices.items()})
    for key, report in original["reports"].items():
        assert {k: results[key][k] for k in report} == report
    relabeled = [replace(c, task="none", difficulty="none", budget="none") for c in data.primary]
    assert rep.predict(replace(data, primary=relabeled), matrices) == predictions
    with pytest.raises(ValueError, match="training split"):
        rep.predict(replace(data, train=data.primary), matrices)
    with pytest.raises(ValueError, match="misaligned"):
        rep.predict(data, {k: m[:-1] for k, m in matrices.items()})


def test_bootstrap_samples_whole_topics_within_domain(data: rep.Corpus) -> None:
    truth = [rep.Prediction(c.task, rep.v2.Estimate(c.difficulty, c.budget)) for c in data.primary]
    wrong = rep.Prediction("coding", rep.v2.Estimate("hard", ""))
    # Correlated outcomes: either all three questions in a topic miss, or none do.
    one = [wrong if c.topic == "grid_routes" else p for c, p in zip(data.primary, truth, strict=True)]
    result = rep.paired(data, one, truth)
    assert result["budget_matches"] == {"delta_pp": -4.167, "interval_pp": [-12.5, 0.0],
                                        "positive_topics": 0, "negative_topics": 1}
    assert result["unnecessary_cloud"]["interval_pp"] == [0, 0]
    flipped = replace(data, primary=data.primary[::-1])
    assert rep.paired(flipped, one[::-1], truth[::-1]) == result
    # With an entire domain wrong, every stratified resample must lose exactly 12.
    domain = [wrong if c.domain == "math" else p for c, p in zip(data.primary, truth, strict=True)]
    assert rep.paired(data, domain, truth)["budget_matches"]["interval_pp"] == [-16.667, -16.667]


def test_diagnostics_never_change_primary_or_bypass_host(data: rep.Corpus) -> None:
    truth = [rep.Prediction(c.task, rep.v2.Estimate(c.difficulty, c.budget)) for c in data.primary + data.variants]
    cloud = rep.Prediction("knowledge", rep.v2.Estimate("hard", "cloud_fast"))
    rows = truth + [cloud] * 6
    rows[72] = cloud
    report = rep.evaluate(data, {"linear_v2": rows})["linear_v2"]
    assert report["counts"]["budget_matches"] == report["task"]["correct"] == 72
    assert report["paraphrases"]["same_budget"] == report["paraphrases"]["variant_correct"] == 17
    assert report["lookup"] == {"levels": {"hard": 6}, "budgets": {"cloud_fast": 6}}
    rows[89] = cloud
    with pytest.raises(ValueError, match="local-only"):
        rep.evaluate(data, {"linear_v2": rows})


@pytest.mark.parametrize("name", r3.native.PROFILES)
def test_published_replication(data: rep.Corpus, name: str) -> None:
    report = json.loads((rep.ROOT / f"{name}.json").read_text())
    assert report["model"] == name and report["benchmark"] == "xacr-v2.1"
    protocol = (rep.ROOT / "PROTOCOL.md").read_text()
    inputs = [rep.v2.CORPUS, rep.ROOT / "topics.tsv", rep.ROOT / "lookup.txt"]
    hashes = {str(p.relative_to(rep.v2.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    assert report["sha256"] == hashes and all(h in protocol for h in hashes.values())
    stats = report["extraction"]
    assert stats["rows"] == 240 and stats["tap_index"] == {"qwen4": 20, "muse": 26}[name]
    assert max(stats["replay_max_abs"].values()) <= r3.native.REPLAY_TOLERANCE
    assert 0 < stats["p50_ms"] <= stats["p95_ms"]
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert all(x.text not in encoded for x in data.inputs + [c.inputs for c in data.train])
    assert "dev_gate_failures" not in encoded and "logits" not in encoded
    reports = report["reports"]
    assert set(reports) == {"linear_v2", *r3.TAPS}
    baseline = rep.v2.evaluate(data.primary, rep.v2.fit_probes(data.train)["linear_v2"])
    assert {k: reports["linear_v2"][k] for k in baseline} == baseline
    for key, r in reports.items():
        assert r["counts"]["total"] == r["task"]["total"] == 72
        assert r["counts"]["forbidden"] == 0 and r["pairs"]["topics"] == 24
        assert r["paraphrases"]["total"] == 18
        assert sum(r["lookup"]["budgets"].values()) == sum(r["lookup"]["levels"].values()) == 6
        if key in r3.TAPS:
            for metric in ("budget_matches", "unnecessary_cloud"):
                expected = r["counts"][metric] - baseline["counts"][metric]
                assert r["paired_vs_linear"][metric]["delta_pp"] == round(expected * 100 / 72, 3)
