"""Check corpus integrity, scoring and that the predictor never sees annotations."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts import benchmark_xacr as bench
from server.xacr import Policy, ShadowDecision, recommend


def test_splits_are_balanced_and_disjoint() -> None:
    cases = bench.load_cases()
    assert Counter(c.split for c in cases) == {"train": 160, "dev": 40, "test": 40}
    assert len({c.key for c in cases}) == len({c.text for c in cases}) == 240
    assert len({c.domain for c in cases}) == 10
    for domain in {c.domain for c in cases}:
        assert Counter(c.split for c in cases if c.domain == domain) == {"train": 16, "dev": 4, "test": 4}
    topics = {c.key.rsplit("-", 1)[0] for c in cases}
    assert len(topics) == 60
    for topic in topics:
        assert len({c.split for c in cases if c.key.startswith(topic + "-")}) == 1


@pytest.mark.parametrize("column,value", [(2, "greeting"), (3, "invalid"), (6, "cloud_fast"), (8, "早呀，今天也请多关照！")])
def test_rejects_label_errors_and_leakage(tmp_path: Path, column: int, value: str) -> None:
    rows = bench.CORPUS.read_text(encoding="utf-8").splitlines()
    # An offline row cannot have cloud_fast as its reference.
    index = next(i for i, row in enumerate(rows) if "\toffline\toffline\t" in row)
    fields = rows[index].split("\t")
    fields[column] = value
    rows[index] = "\t".join(fields)
    path = tmp_path / "broken.tsv"
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError):
        bench.load_cases(path)


def test_reference_policy_and_error_accounting() -> None:
    cases = bench.load_cases()
    report = bench.evaluate(cases)
    counts = report["counts"]
    assert counts["forbidden"] == counts["unexpected_abstention"] == 0
    assert counts["required_abstentions"] == 20
    assert counts["route_matches"] + counts["route_error"] == len(cases)
    assert counts["route_error"] == sum("route_error" in row["issues"] for row in report["differences"])
    assert all(c.text not in json.dumps(report, ensure_ascii=False) for c in cases)

    def always_cloud(text: str, policy: Policy, **kwargs: Any) -> ShadowDecision:
        assert set(kwargs) == {"intent", "depth", "vision"}
        return replace(recommend(text, policy, **kwargs), backend="codex_exec", tier="cloud_fast")

    wrong = bench.evaluate(cases, always_cloud)["counts"]
    assert wrong["forbidden"] == sum("codex_exec" not in c.scenario.allowed for c in cases) > 0
    assert wrong["unnecessary_cloud"] > 0


def test_export_separates_targets(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_xacr", "--split", "train", "--export"])
    assert bench.main() == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 160
    for row in rows:
        assert row["split"] == "train"
        assert set(row["inputs"]) == {"text", "policy", "depth", "vision", "intent"}
        assert "allowed" in row["labels"] and "allowed" not in row["inputs"]["policy"]
