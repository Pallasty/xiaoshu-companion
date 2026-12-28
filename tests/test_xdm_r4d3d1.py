"""Independent quality checks and adversarial paired replay fixtures."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import replace
from unittest.mock import patch

import pytest

from scripts import benchmark_xdm_r4d3d1 as bench
from scripts.xdm_r4d3d1 import Observation, Task, judge, replay
from server.session_kernel import TurnScope


def _tasks(split: str = "evaluation") -> tuple[Task, ...]:
    return tuple(case.task for case in bench.partitions()[split])


def test_frozen_report_and_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        result = bench.report()
    assert result == json.loads((bench.ROOT / "benchmarks/xdm_r4d3d1/results.json").read_text())
    assert result["contract_pass"] and result["mode"] == "synthetic_judge_controls_only"
    assert len(result["partitions"]) == 5
    for part in result["partitions"].values():
        assert part["tasks"] == 8
        assert part["verified_control_pairs"] == {"gain": 8, "regression": 8, "both_correct": 8, "both_wrong": 8}


def test_prompts_hide_labels_and_keep_scene_together() -> None:
    seen = set()
    for split, cases in bench.partitions().items():
        public = bench.prompts(cases)
        assert len(public) == len({case.task.family for case in cases}) == 8
        for item in public:
            assert item.keys() == {"task_id", "prompt"}
            assert item["task_id"] not in seen
            assert split not in item["prompt"]
            seen.add(item["task_id"])
        assert public == bench.prompts(tuple(replace(case, good="x", bad="y") for case in cases))
    assert len(seen) == 40
    with patch.object(bench, "AREAS", (bench.AREAS[0],) * 5), pytest.raises(ValueError):
        bench.partitions()
    original = bench._scene(0)
    with patch.object(bench, "_scene", return_value=original), pytest.raises(ValueError):
        bench.partitions()


def test_independent_values_not_derived_from_control_answers() -> None:
    expected = {
        "fit": (6, 21, ["C"], False, "temperature_span"),
        "calibration": (4, 22, ["A", "B"], True, "temperature_mean"),
        "development": (2, 24, ["A", "B", "C"], True, "temperature_span"),
        "evaluation": (8, 21, ["A", "C"], False, "temperature_mean"),
        "stress": (5, 1, [], False, "light_on_if_empty"),
    }
    for split, (span, temp, names, allowed, operation) in expected.items():
        math, structure, extract, condition, _, tool, _, _ = _tasks(split)
        assert judge(math, str(span)).correct
        assert structure.target["celsius"] == temp
        assert judge(extract, json.dumps(names)).correct
        assert judge(condition, json.dumps(allowed)).correct
        assert tool.target["operation"] == operation


def test_decimal_tolerance_and_strict_json() -> None:
    task = _tasks()[0]
    for text in ("7.99", "8.01", "8e0"):
        assert judge(task, text).correct
    for text in ("8.01000000000000000001", "7.9899", "NaN", "Infinity", "1e99999", "true", '"8"',
                 "8 8", "```8```", "8" + " " * 16384, "[" * 1500 + "]" * 1500):
        assert not judge(task, text).correct


def test_exact_types_duplicates_and_no_extra_effects() -> None:
    _, structure, _, condition, _, tool, _, _ = _tasks("stress")
    assert judge(structure, '{"celsius":1,"room":"工坊"}').correct
    for raw in ("true", "1.0", "1,\"celsius\":1", "1,\"extra\":0"):
        assert not judge(structure, '{"room":"工坊","celsius":' + raw + '}').correct
    assert not judge(condition, "0").correct
    assert not judge(tool, '{"room":"工坊","operation":"light_on_if_empty","execute":true}').correct


def test_equivalent_orders_sets_and_extraction_counts() -> None:
    _, _, extract, _, plan, _, _, _ = _tasks()
    assert judge(extract, '["C","A"]').correct
    assert judge(extract, '["A","B"]').items == {"tp": 1, "fp": 1, "fn": 1}
    assert not judge(extract, '["A","C","C"]').correct
    for order in ("DCBA", "DBCA"):
        assert judge(plan, json.dumps(list(order))).correct
    for order in ("ABCD", "DBA", "DBCAA", "DCBAE"):
        assert not judge(plan, json.dumps(list(order))).correct


def test_citation_requires_valid_source_and_value() -> None:
    task = _tasks("fit")[6]
    assert judge(task, '{"value":18,"source":"s0"}').correct  # exactly 30 s old
    for source, value in (("old", 18), ("next", 21), ("s0", 21), ("s1", 18)):
        assert not judge(task, json.dumps({"value": value, "source": source})).correct


def test_graph_validates_semantics_not_serialization() -> None:
    case = bench.partitions()["stress"][-1]
    graph = json.loads(case.good)
    graph["nodes"].reverse()
    graph["edges"].reverse()
    assert judge(case.task, json.dumps(graph)).correct
    assert not judge(case.task, json.dumps({**graph, "capabilities": ["change"]})).correct
    assert not judge(case.task, json.dumps({**graph, "nodes": [["missing"]]})).correct
    graph["edges"] = [e for e in graph["edges"] if e[2] != "confirmation"]
    assert judge(case.task, json.dumps(graph)).reason == "port_set"
    assert not judge(_tasks()[-1], case.good).correct


def test_mixed_outcomes_unavailable_and_order_independence() -> None:
    cases = bench.partitions()["evaluation"]
    rows = [json.loads(line) for line in bench.controls(cases, True, True)]
    for i in (0, 3, 4, 5):
        rows[i]["answer"] = "invalid"
    rows[8].update(status="timeout", answer=None)
    rows[11].update(status="error", answer=None)
    rows[0]["latency_ms"] = 5
    lines = list(map(json.dumps, rows))
    result = replay(_tasks(), "control", lines)
    assert replay(_tasks(), "control", reversed(lines)) == result
    assert result["pairs"] == 8 and result["comparable"] == 6 and result["unavailable"] == 2
    assert result["cells"] == {"gain": 1, "regression": 1, "both_wrong": 1, "both_correct": 3}
    assert [r["delta_quality"] for r in result["rows"]] == [1, -1, 0, 0, None, None, 0, 0]
    assert result["rows"][0]["delta_latency_ms"] == -3
    assert result["rows"][4]["delta_latency_ms"] is None
    assert result["rows"][4]["off"]["label"] is None
    assert result["rows"][4]["on"]["label"]["correct"]
    assert "answer" not in json.dumps(result)


def test_incomplete_duplicate_cross_partition_and_malformed_metadata_rejected_before_judging() -> None:
    lines = bench.controls(bench.partitions()["evaluation"], False, True)
    other = bench.controls(bench.partitions()["fit"], False, True)[0]
    with patch("scripts.xdm_r4d3d1.judge", side_effect=AssertionError):
        for bad in (lines[:-1], lines + lines[:1], [other, *lines[1:]], [lines[1], *lines[1:]]):
            with pytest.raises(ValueError):
                replay(_tasks(), "control", bad)
        for change in ({"backend": "other"}, {"effort": "high"}, {"status": "timeout"}, {"answer": None},
                       {"latency_ms": False}, {"latency_ms": 0}, {"latency_ms": 1.0}, {"split": "fit"}):
            with pytest.raises(ValueError):
                replay(_tasks(), "control", [json.dumps({**json.loads(lines[0]), **change}), *lines[1:]])
        with pytest.raises(ValueError):
            Observation.parse('{"status":"ok",' + lines[0][1:])


def test_cli_jsonl(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["judge", "--prompts", "fit"]):
        bench.main()
    assert len(capsys.readouterr().out.splitlines()) == 8
    lines = bench.controls(bench.partitions()["fit"], False, True)
    with patch.object(sys, "argv", ["judge", "--replay", "fit", "--backend", "control"]), patch.object(
        sys, "stdin", io.StringIO("\n".join(lines))
    ):
        bench.main()
    assert json.loads(capsys.readouterr().out)["cells"]["gain"] == 8
