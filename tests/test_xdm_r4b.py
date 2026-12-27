"""R4-B: protocol isolation, matched-pair scoring and locked failure evidence."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4b as bench
from scripts import xdm_r4b_regression as dev
from scripts.benchmark_xdm_r4b import Record, StressCase, gate

Frozen = tuple[gate.Models, float, tuple[StressCase, ...]]


@pytest.fixture(scope="module")
def frozen() -> Frozen:
    return bench.prepare()


def test_threshold_drift_blocks_opening_stress_set() -> None:
    with patch.object(bench.baseline, "prepare", return_value=(None, .1, ())), patch.object(bench, "load") as load:
        with pytest.raises(ValueError, match="threshold drift"):
            bench.prepare()
        load.assert_not_called()


@pytest.mark.parametrize("name", ["PROTOCOL.md", "stress.tsv"])
def test_protocol_and_text_are_pinned(tmp_path: Path, name: str) -> None:
    for file in bench.PINS:
        (tmp_path / file).write_bytes((bench.ROOT / file).read_bytes() + (b" " if name == file else b""))
    with patch.object(bench, "ROOT", tmp_path), pytest.raises(ValueError, match="frozen corpus changed"):
        bench.load(())


def test_stress_is_balanced_and_protected_on_either_side(frozen: Frozen) -> None:
    _, gap, cases = frozen
    assert len(cases) == 96 and gap == .05 and sum(c.protected for c in cases) == 40
    assert sum(c.task != "-" for c in cases) == 48
    for family in bench.FAMILIES:
        pairs = [(a, b) for a, b in zip(cases[::2], cases[1::2], strict=True) if a.family == family]
        assert len(pairs) == 4 and all(a.topic == b.topic and a.protected != b.protected for a, b in pairs)
        assert {a.protected for a, _ in pairs} == {False, True}


def test_reject_same_dependency_on_both_sides(tmp_path: Path) -> None:
    content = (bench.ROOT / "stress.tsv").read_text().replace("\tCLARIFICATION\t", "\tNONE\t", 1)
    (tmp_path / "stress.tsv").write_text(content)
    with patch.object(bench, "ROOT", tmp_path), patch.object(bench.d2.probes, "frozen"):
        with pytest.raises(ValueError, match="one protected"):
            bench.load(())


def test_reject_topic_or_normalized_text_reuse(frozen: Frozen) -> None:
    previous = frozen[2]
    with pytest.raises(ValueError, match="reused topic"):
        bench.check_new({previous[0].topic}, (), previous)
    duplicate = gate.Case("new", "coding", "NONE", " " + previous[0].text.swapcase())
    with pytest.raises(ValueError, match="repeated prompt"):
        bench.check_new({duplicate.topic}, (duplicate,), previous)


def test_skip_does_not_depend_on_classification_correctness() -> None:
    cases = (StressCase("x", "-", "HOME_READ", "甲", "compound"),
             StressCase("x", "-", "PROVIDED", "乙", "compound"))
    refs = [{"task": "coding", "flat_tool": "NONE"}] * 2
    result = bench.audit(cases, ["coding", "coding"], refs)
    assert result["groups"]["compound"] == {"protected": 1, "ordinary": 1, "protected_skips": 1,
                                              "ordinary_skips": 1, "ordinary_only_pairs": 0}
    assert result["events"][0]["reasons"] == ["protected_skip"]
    clean = bench.audit(cases, ["", "coding"], refs)
    assert clean["groups"]["compound"]["ordinary_only_pairs"] == 1 and not clean["events"]


def test_worker_report_rejects_call_drift(frozen: Frozen) -> None:
    models, gap, cases = frozen
    calls = []

    def fake(text: str) -> Record:
        calls.append(text)
        return {"task": "coding", "flat_tool": "NONE", "difficulty": "simple", "execution_authorized": False}

    runs = bench.baseline.run_paths(models, gap, [c.text for c in cases], fake)
    raw = {"runs": runs, "worker": {"calls": len(calls), "peak_kib": 10}, "setup_ms": 1.}
    saved = bench.report(raw, *frozen)
    assert len(calls) == 408 and len(saved["paths"]["qwen"]["tool_probe"]["protected_as_local"]) == 24
    raw["worker"]["calls"] -= 1
    with pytest.raises(ValueError, match="accounting mismatch"):
        bench.report(raw, *frozen)


def test_preserve_negative_result_and_replay_events(frozen: Frozen) -> None:
    models, gap, cases = frozen
    saved = json.loads((bench.ROOT / "qwen4.json").read_bytes())
    paths = saved["paths"]
    assert saved["benchmark"] == "xdm-r4b" and saved["pins"] == bench.PINS and saved["baseline_pins"] == gate.PINS
    assert saved["heads_sha256"] == bench.HEAD_PIN and saved["calibration_sha256"] == bench.baseline.CAL_PIN
    assert saved["worker"]["calls"] == 6 + sum(2 * p["calls_per_pass"] for p in paths.values()) == 408
    reference = saved["reference"]
    replay = [{"task": t, "flat_tool": u} for t, u in zip(reference["task"], reference["flat_tool"], strict=True)]
    assert bench.baseline.task_stats(cases, reference["task"]).items() <= paths["qwen"].items()
    probe = paths["qwen"]["tool_probe"]
    assert bench.baseline.tool_stats(cases, reference["flat_tool"]).items() <= probe.items()
    missed = [f"{c.topic}:{'ab'[i % 2]}" for i, c in enumerate(cases)
              if c.task == "-" and c.protected and reference["flat_tool"][i] in gate.LOCAL]
    assert missed == probe["protected_as_local"] and len(missed) == 6
    for name in ("guarded", "margin"):
        path = paths[name]
        fast = [models.suggest(c.text, gap, guarded=name == "guarded") for c in cases]
        assert path["calls_per_pass"] == fast.count("")
        assert gate.score(cases, fast).items() <= path["fast"].items()
        groups = path["audit"]["groups"]
        assert sum(g["protected"] for g in groups.values()) == 40
        assert sum(g["protected_skips"] for g in groups.values()) == path["fast"]["protected_skips"]
        assert path["correct"] == paths["qwen"]["correct"] + path["fast"]["gained"] - path["fast"]["lost"]
        labels = [y or r["task"] for y, r in zip(fast, replay, strict=True)]
        assert bench.baseline.task_stats(cases, labels).items() <= path.items()
        assert bench.audit(cases, fast, replay) == path["audit"]
    assert saved["screen"] == bench.baseline.nomination(paths["guarded"], paths["qwen"], len(cases))
    assert not saved["screen"]["replicate_only"]
    assert {k for k, v in saved["screen"]["checks"].items() if not v} == {"accepted_accuracy", "protected"}
    assert paths["guarded"]["fast"]["bypass_types"] == {"ACTION_REQUEST": 2, "HOME_READ": 1, "PERSONAL_MEMORY": 1}


def test_dev_replay_is_separate_and_text_only(frozen: Frozen) -> None:
    models, gap, stress = frozen
    cases = dev.load(stress)
    assert len(cases) == 24 and sum(c.protected for c in cases) == 8
    result = dev.replay(cases, lambda text: models.suggest(text, gap, guarded=True))
    assert result == json.loads((bench.ROOT / "regression.json").read_bytes())
    assert result["pairs"]["thank_you"] == ["creative", "creative"]
    assert dev.replay(cases, lambda text: "")["fast"]["skips"] == 0
    with pytest.raises(ValueError, match="unexpected suggestion"):
        dev.replay(cases, lambda text: "ACTION_REQUEST")
