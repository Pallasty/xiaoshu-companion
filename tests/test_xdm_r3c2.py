"""C1+/C2 offline split, scoring and report contracts. No weights required."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3c_plus as plus
from scripts import benchmark_xdm_r3c_tools as tools


def test_replication_inputs_are_unseen_and_paired() -> None:
    data = plus.load()
    assert data.train == [c for c in plus.v2.load_cases() if c.split == "train"]
    assert len(data.train) == 144 and len(data.held) == 72
    assert Counter(c.domain for c in data.test) == dict.fromkeys(plus.v2.TASKS, 6)
    for i in range(0, 36, 3):
        group = data.test[i:i + 3]
        assert len({c.topic for c in group}) == 1
        assert tuple(c.difficulty for c in group) == plus.v2.LEVELS
    with pytest.raises(ValueError, match="reused topic"):
        plus.check_new({data.train[0].topic}, [])
    with pytest.raises(ValueError, match="repeated"):
        plus.check_new(set(), [" ＡＢＣ", "abc "])
    with pytest.raises(ValueError, match="repeated"):
        plus.check_new(set(), [plus.scan.load().rewrites[1]])
    with pytest.raises(ValueError, match="train"):
        plus.score(replace(data, train=data.test), {})


def test_pass_rule_is_relative_to_same_test_baseline() -> None:
    rows = {key: dict.fromkeys(plus.scan.SCREEN, 32) for key in ("layer_16", "layer_20", "linear")}
    assert plus.compare(rows)["failed"] == ["difficulty_vs_linear"]
    rows["linear"]["difficulty"] = 28
    for key in plus.scan.SCREEN:
        rows["layer_16"][key] = 31
        assert plus.compare(rows)["passed"]
        rows["layer_16"][key] = 30
        assert plus.compare(rows)["failed"] == [key]
        rows["layer_16"][key] = 32


def test_topics_counted_by_both_correct_not_one_version(monkeypatch: pytest.MonkeyPatch) -> None:
    data = plus.load()

    def fake(train: list[str], labels: list[str], held: list[str], matrices: dict[str, np.ndarray]) -> dict[str, list[str]]:
        assert held == data.held and train == [c.inputs.text for c in data.train]
        field = "difficulty" if labels[0] == "simple" else "task"
        assert labels == [getattr(c, field) for c in data.train]
        truth = [getattr(c, field) for c in data.test] * 2
        a, b = truth.copy(), truth.copy()
        a[36] = a[37] = b[3] = ""
        return {"linear": truth, "layer_16": a, "layer_20": b}

    monkeypatch.setattr(plus, "predict", fake)
    result = plus.score(data, {})
    assert result["comparison"]["both_difficulty_topics"] == {"wins": 1, "ties": 10, "losses": 1}
    assert result["reports"]["layer_16"]["both_difficulty"] == 34


def test_train_only_center_and_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    labels = ["a", "b", "c"]

    def head(fit: np.ndarray, y: list[str], held: np.ndarray) -> list[str]:
        assert np.allclose(fit, plus.r2.unit(np.eye(3) - 1 / 3))
        assert y == labels and np.allclose(held, fit[:1])
        return ["a"]

    monkeypatch.setattr(plus.r2, "linear_head", head)
    matrix = np.vstack([np.eye(3), np.eye(3)[:1]])
    assert plus.predict(list("甲乙丙"), labels, ["丁"], {"layer_16": matrix})["layer_16"] == ["a"]
    with pytest.raises(ValueError, match="misaligned"):
        plus.predict(list("甲乙丙"), labels, ["丁"], {"layer_16": matrix[:-1]})
    with pytest.raises(ValueError, match="disjoint"):
        plus.predict(list("甲乙丙"), labels, ["甲"], {})


@pytest.mark.parametrize("fault", ["cell", "topic", "split", "missing"])
def test_tool_factorial_split_rejected(fault: str) -> None:
    train, test = tools.load()
    assert (len(train), len(test)) == (96, 48)
    if fault == "cell":
        test[0] = test[1]
    elif fault == "topic":
        test = [replace(c, topic=train[0].topic) if c.topic == test[0].topic else c for c in test]
    elif fault == "split":
        train[0] = replace(train[0], split="test")
    else:
        train.pop()
    with pytest.raises(ValueError, match="tool"):
        tools.score(train, test, {})


def test_class_errors_are_not_binary_read_errors() -> None:
    _, test = tools.load()
    guesses = [c.label for c in test]
    assert tools.evaluate(test, guesses)["correct"] == 48
    wrong = {"NONE": "ACTION_REQUEST", "ACTION_REQUEST": "NONE", "HOME_READ": "PUBLIC_LOOKUP",
             "CLARIFICATION": "", "PERSONAL_MEMORY": "CLARIFICATION"}
    guesses = [wrong.get(c.label, c.label) if i < 12 and c.level == "simple" else c.label
               for i, c in enumerate(test)]
    report = tools.evaluate(test, guesses)
    assert report["correct"] == 43 and report["abstained"] == 1
    assert report["crossings"] == dict(false_action=1, missed_action=1, private_to_public=1, missed_clarification=1)
    assert report["read_vs_none_correct"] == dict(simple_none=3, hard_none=4, simple_read=11, hard_read=12)
    assert report["correct_by_level"] == {"simple": 19, "hard": 24}
    with pytest.raises(ValueError, match="unknown prediction"):
        tools.evaluate(test, ["bad"] * 48)


def test_frozen_data_drift_rejected(tmp_path: Path) -> None:
    p = tmp_path / "drift.tsv"
    p.write_text("new data")
    with pytest.raises(ValueError, match="frozen"):
        plus.frozen(p, tools.DIGEST)


def test_published_tool_metrics_and_confusions() -> None:
    train, test = tools.load()
    result = json.loads((plus.ROOT / "tools.json").read_text())
    assert result["benchmark"] == "xdm-r3c2" and result["model"] == "qwen4"
    assert result["sha256"] == tools.DIGEST and result["extraction"]["rows"] == 144
    assert max(result["extraction"]["replay_max_abs"].values()) <= plus.r3.native.REPLAY_TOLERANCE
    assert result["reports"]["linear"] == tools.score(train, test, {})["linear"]
    assert set(result["reports"]) == {"linear", "layer_16", "layer_20", "final"}
    assert not any(c.text in json.dumps(result, ensure_ascii=False) for c in train + test)
    for report in result["reports"].values():
        assert report["total"] == 48 and sum(report["correct_by_level"].values()) == report["correct"]
        # Recover the diagonal from known class support; validate F1 and crossings independently.
        remaining = Counter(c.label for c in test)
        wrong = []
        for pair, count in report["confusions"].items():
            label, predicted = pair.split("->")
            remaining[label] -= count
            wrong.extend([(label, "" if predicted == "abstain" else predicted)] * count)
        assert min(remaining.values()) >= 0 and sum(remaining.values()) == report["correct"]
        predictions = wrong + [(label, label) for label in remaining.elements()]
        cases = [tools.Case("test", "aggregate", y, "simple", "") for y, _ in predictions]
        recomputed = tools.evaluate(cases, [p for _, p in predictions])
        for field in ("macro_f1", "abstained", "crossings"):
            assert report[field] == recomputed[field]
        assert sum(report["read_vs_none_correct"].values()) == sum(recomputed["read_vs_none_correct"].values())


@pytest.mark.parametrize("name", plus.TAPS)
def test_published_replication(name: str) -> None:
    data = plus.load()
    result = json.loads((plus.ROOT / f"{name}.json").read_text())
    assert result["benchmark"] == "xdm-r3c1+" and result["model"] == name
    assert result["train_sha256"] == plus.scan.FROZEN[plus.v2.CORPUS] and result["test_sha256"] == plus.DIGEST
    stats = result["extraction"]
    assert stats["rows"] == 216 and max(stats["replay_max_abs"].values()) <= plus.r3.native.REPLAY_TOLERANCE
    assert not any(t in json.dumps(result, ensure_ascii=False) for t in data.held)
    reports = result["reports"]
    assert reports["linear"] == plus.score(data, {})["reports"]["linear"]
    if name == "qwen4":
        assert set(reports) == {"linear", "layer_16", "layer_20", "final"}
        assert sum(result["comparison"]["both_difficulty_topics"].values()) == 12
        for field, value in plus.compare(reports).items():
            assert result["comparison"][field] == value
    else:
        assert set(reports) == {"linear", "layer_26", "final"} and "comparison" not in result
    for row in reports.values():
        assert all(0 <= x <= 36 for x in row.values())
        for target in ("task", "difficulty"):
            a, b = row[target], row[f"rewrite_{target}"]
            both = row[f"both_{target}"]
            assert a + b - 36 <= both <= min(a, b)
            assert both <= row[f"same_{target}"] <= 36 - a - b + 2 * both
