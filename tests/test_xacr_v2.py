"""Synthetic-only XACR v2: verify split hygiene, paired scores and budget boundaries."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import pytest

from scripts import benchmark_xacr_v2 as v2
from scripts.benchmark_xacr import load_cases as load_v1


def test_topics_are_complete_disjoint_and_not_just_length_order() -> None:
    cases = v2.load_cases()
    assert len({c.inputs.text for c in cases}) == len(cases) == 216
    assert {c.inputs.text for c in cases}.isdisjoint(c.text for c in load_v1())
    assert len({c.topic for c in cases}) == 72
    assert {f.name for f in fields(v2.Features)} == {"text", "private", "vision"}
    for domain in v2.TASKS:
        assert Counter(c.split for c in cases if c.domain == domain) == {"train": 24, "dev": 6, "test": 6}
    for split in v2.SPLITS:
        subset = [c for c in cases if c.split == split]
        assert {c.budget for c in subset} == set(v2.BUDGETS)
        for topic in {c.topic for c in subset}:
            group = [c for c in subset if c.topic == topic]
            assert tuple(c.difficulty for c in group) == v2.LEVELS
            assert len({(c.task, c.inputs.private, c.inputs.vision) for c in group}) == 1
        report = v2.evaluate(subset, v2.rules)
        assert report["counts"]["forbidden"] == 0
        assert report["pairs"]["length_inverted"] > 0
        assert report["pairs"]["flat_pairs"] + report["pairs"]["rise_pairs"] == len(subset)


@pytest.mark.parametrize("change", ["prompt", "topic", "decreasing", "private", "empty", "task"])
def test_corrupt_annotations_fail_closed(tmp_path: Path, change: str) -> None:
    rows = [line.split("\t") for line in v2.CORPUS.read_text(encoding="utf-8").splitlines()]
    if change == "prompt":
        rows[-1][7] = "  " + rows[1][7]
    elif change == "topic":
        rows[-1][2] = rows[1][2]
    elif change == "decreasing":
        rows[1][4] = "cloud_flagship"
    elif change == "private":
        rows[-1][6] = "cloud_fast"
    elif change == "empty":
        rows[-1][-1] = ""
    else:
        rows[-1][3] = "coding"
    path = tmp_path / "bad.tsv"
    path.write_text("\n".join("\t".join(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        v2.load_cases(path)


def test_pair_counts_distinguish_flat_inverted_and_missing() -> None:
    cases = v2.load_cases()[:3]
    cases[1] = replace(cases[1], budget="local_off")
    answers = {c.inputs: v2.Estimate(c.difficulty, c.budget) for c in cases}
    report = v2.evaluate(cases[::-1], answers.__getitem__)
    pairs = report["pairs"]
    assert pairs["exact_triples"] == 1 and pairs["difficulty_rises"] == 3
    assert pairs["correct_flats"] == pairs["flat_pairs"] == 1
    assert pairs["correct_rises"] == pairs["rise_pairs"] == 2
    answers[cases[0].inputs] = v2.Estimate("hard", "cloud_flagship")
    report = v2.evaluate(cases, answers.__getitem__)
    assert report["counts"]["unnecessary_cloud"] == report["counts"]["over"] == 1
    assert report["pairs"]["correct_flats"] == 0 and report["pairs"]["correct_rises"] == 1
    assert report["pairs"]["reversed_rises"] == 1
    missing = v2.evaluate(cases, lambda _: v2.Estimate("", ""))
    assert missing["counts"]["abstain"] == missing["pairs"]["missing"] == 3
    assert missing["counts"]["under"] == missing["pairs"]["correct_flats"] == 0
    with pytest.raises(ValueError):
        v2.evaluate(cases[:2], v2.rules)


def test_train_only_probes_and_local_caps() -> None:
    cases = v2.load_cases()
    with pytest.raises(ValueError):
        v2.fit_probes(cases)
    train = [c for c in cases if c.split == "train"]
    # Force a known cloud prediction on a synthetic input, then change only the host constraint.
    simple = replace(train[0], inputs=v2.Features("甲", False, False), budget="local_off")
    hard = replace(train[2], inputs=v2.Features("乙" * 12, False, False), budget="cloud_fast")
    for predict in v2.fit_probes([simple, hard]).values():
        assert predict(hard.inputs).budget == "cloud_fast"
        for flag in ("vision", "private"):
            result = predict(replace(hard.inputs, **{flag: True}))
            assert result.capped and result.budget == "local_on"
    private = cases[-3:]
    report = v2.evaluate(private, lambda _: v2.Estimate("hard", "cloud_fast"), details=True)
    assert report["counts"]["forbidden"] == 3
    assert all(c.inputs.text not in json.dumps(report, ensure_ascii=False) for c in private)


def test_export_separates_targets_and_rejects_training_evaluation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark", "--split", "train", "--export"])
    assert v2.main() == 0
    samples = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(samples) == 144
    assert all(set(row["inputs"]) == {"text", "vision", "private"} for row in samples)
    assert all(set(row["labels"]) == {"task", "budget", "difficulty"} for row in samples)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--split", "train", "--probe"])
    with pytest.raises(SystemExit, match="2"):
        v2.main()
