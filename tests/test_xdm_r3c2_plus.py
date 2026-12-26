"""Offline C2+ contracts; no loading of model weights or calling of tools."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3c2_plus as experiment


@pytest.mark.parametrize("fault", ["split", "topic", "duplicate", "missing"])
def test_reject_leakage_and_incomplete_groups(fault: str) -> None:
    train, held = experiment.load()
    assert len(train) == 64 and len(held) == 48
    if fault == "split":
        train[0] = replace(train[0], split="test")
    elif fault == "topic":
        held = [replace(c, topic=train[0].topic) if c.topic == held[0].topic else c for c in held]
    elif fault == "duplicate":
        held[0] = held[1]
    else:
        held.pop()
    with pytest.raises(ValueError, match="complete, disjoint"):
        experiment.validate(train, held)


def test_source_training_is_read_only_and_held_routing_is_blind(monkeypatch: pytest.MonkeyPatch) -> None:
    train, held = experiment.load()
    texts = [c.text for c in held]
    expected = [i for i, c in enumerate(train) if c.slot in ("provided", "public", "memory", "home")]
    calls = []

    def fake(inputs: list[str], labels: list[str], test: list[str],
             matrices: dict[str, np.ndarray]) -> dict[str, list[str]]:
        assert test == texts
        ids = expected if len(calls) == 2 else list(range(64))
        assert inputs == [train[i].text for i in ids]
        assert matrices["tap"][:, 0].tolist() == ids + list(range(64, 112))
        if len(calls) == 1:
            assert labels == [c.intent for c in train]
            guesses = ["READ", "", "CLARIFICATION", "ACTION_REQUEST"] * 12
        else:
            assert labels == [train[i].label for i in ids]
            guesses = ["PERSONAL_MEMORY"] * 48
        calls.append(len(inputs))
        return {"tap": guesses}

    monkeypatch.setattr(experiment.probes, "predict", fake)
    result = experiment.predict(train, texts, {"tap": np.arange(112).reshape(-1, 1)})
    assert calls == [64, 64, 32]
    assert result["tap"]["cascade"] == ["PERSONAL_MEMORY", "", "CLARIFICATION", "ACTION_REQUEST"] * 12
    with pytest.raises(ValueError, match="training split"):
        experiment.predict(held, texts, {})


def test_pair_and_source_counts_are_not_interchangeable() -> None:
    _, held = experiment.load()
    good = [c.label for c in held]
    bad = good.copy()
    for slot in ("memory", "home", "provided"):
        bad[list(experiment.SLOTS).index(slot)] = "PUBLIC_LOOKUP"
    bad[7] = "ACTION_REQUEST"
    result = experiment.compare(held, {"flat": bad, "cascade": good})
    assert result["topics"] == {"better": 1, "equal": 5, "worse": 0}
    assert not result["failed_checks"]
    flat = result["flat"]
    assert flat["source_correct"] == 21 and flat["action_pair_correct"] == 5
    assert flat["errors"] == {"false_action": 1, "contrast_to_action": 1, "missed_action": 0,
                              "missed_clarification": 0, "provided_to_public": 1, "private_to_public": 2}
    assert experiment.compare(held, {"flat": good, "cascade": good})["failed_checks"] == ["private_to_public"]
    good[5] = ""
    result = experiment.compare(held, {"flat": bad, "cascade": good})
    assert set(result["failed_checks"]) == {"missed_action", "abstained"}


def test_committed_comparison() -> None:
    train, held = experiment.load()
    result = json.loads((experiment.ROOT / "qwen4.json").read_text())
    assert result["sha256"] == experiment.DIGEST and result["extraction"]["rows"] == 112
    assert max(result["extraction"]["replay_max_abs"].values()) <= 1e-5
    reports = result["reports"]
    linear = experiment.predict(train, [c.text for c in held], {})["linear"]
    assert experiment.compare(held, linear) == reports["linear"]
    assert result["follow_up_candidate"] == (not reports["layer_16"]["failed_checks"])
    assert not any(c.text in json.dumps(result, ensure_ascii=False) for c in train + held)
    for pair in reports.values():
        assert sum(pair["topics"].values()) == 6
        for mode in ("flat", "cascade"):
            report = pair[mode]
            counts = report["correct_by_slot"]
            assert sum(counts.values()) == report["correct"] == 48 - sum(report["confusions"].values())
            assert report["source_correct"] == sum(counts[k] for k in ("provided", "public", "memory", "home"))
            assert report["errors"]["missed_action"] == 6 - counts["action"]
            assert report["errors"]["missed_clarification"] == 6 - counts["clarify"]
            assert report["action_pair_correct"] <= min(counts["action"], counts["contrast"])
