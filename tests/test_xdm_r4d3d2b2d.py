"""Pressure study invariants. Only mock transport and redacted evidence are needed."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts import benchmark_xdm_r4d3d2b2d as audit
from scripts import collect_xdm_r4d3d2b2d as collector
from scripts import xdm_r4d3d2b2d as bank
from scripts.xdm_r4d3d1 import judge
from scripts.xdm_r4d3d2a import partitions


@pytest.fixture(scope="module")
def cases() -> tuple[bank.Case, ...]:
    return bank.design()


def test_independent_cardinality_and_order(cases: tuple[bank.Case, ...]) -> None:
    layers = Counter()
    for case in cases:
        if case.panel != "extraction":
            continue
        text = case.task.prompt
        values = json.loads(re.search(r'\{[^}]+\}', text)[0])
        assert set(values) == set("ABCDEF")
        if "奇数" in text:
            selected = [k for k, n in values.items() if n % 2]
        elif "偶数" in text:
            selected = [k for k, n in values.items() if not n % 2]
        elif "大于等于" in text:
            selected = [k for k, n in values.items() if n >= 50]
        else:
            assert "小于 50" in text
            selected = [k for k, n in values.items() if n < 50]
        assert len(selected) == case.stratum and judge(case.task, json.dumps(selected)).correct
        layers[case.stratum, case.arms[0]] += 1
    assert layers == {(n, arm): 2 for n in range(7) for arm in ("off", "on")}


def test_balanced_public_constraints_are_independent_of_targets(cases: tuple[bank.Case, ...]) -> None:
    for panel in ("math", "condition", "structure", "tool"):
        group = [c for c in cases if c.panel == panel]
        expected = 3 if panel == "tool" else 1
        for i in range(4):
            assert Counter(c.arms[i] for c in group) == {key: expected for key in bank.ARMS}
        for c in group:
            for key in c.arms:
                body = bank.payload(c, key)
                assert body == bank.payload(replace(c, task=replace(c.task, target=99999)), key)
                assert body["messages"] == [{"role": "user", "content": c.task.prompt}]
                assert body["chat_template_kwargs"]["enable_thinking"] is (key == "on")
                assert ("grammar" in body) == (key == "grammar")
                assert ("response_format" in body) == (key == "schema")
                assert "tools" not in body and "stream" in body and not body["stream"]
            if panel == "tool":
                schema = bank.payload(c, "schema")["response_format"]["json_schema"]["schema"]
                assert set(schema["properties"]["action"]["enum"]) == {"stock", "history", "reject"}
                assert all(x in bank.payload(c, "grammar")["grammar"] for x in bank.ACTIONS)
    assert Counter(c.task.target['action'] for c in cases if c.panel == "tool") == dict.fromkeys(bank.ACTIONS, 4)


def test_budget_changes_only_cap_and_effort(cases: tuple[bank.Case, ...]) -> None:
    group = [c for c in cases if c.panel == "budget"]
    assert {c.task.family for c in group} == {"dag", "tool"}
    assert group[0].arms == group[1].arms[::-1]
    for case in group:
        for key in case.arms:
            mode, cap = key.split('_')
            body = bank.payload(case, key)
            assert body["max_tokens"] == int(cap) in (512, 1024, 2048)
            assert body["chat_template_kwargs"]["enable_thinking"] == (mode == "on")
            assert "grammar" not in body and "response_format" not in body
    assert collector.manifest(cases)["calls"] == 164
    with pytest.raises(ValueError):
        bank.payload(group[0], "on_4096")


@pytest.fixture(scope="module")
def lines(cases: tuple[bank.Case, ...]) -> list[str]:
    answers = {c.task.prompt: c.good for c in partitions()["development"]}
    for case in cases:
        if case.panel != "budget":
            target = case.task.target
            answers[case.task.prompt] = json.dumps(sorted(target) if type(target) is frozenset else target)

    def send(body: dict[str, Any]) -> dict[str, Any]:
        value = answers[body["messages"][0]["content"]]
        message = {"role": "assistant", "content": "<think>private-test</think>" + value}
        return {"model": "qwen4", "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 11}}

    return list(collector.capture(cases, "mock", send))


def test_full_mock_replay_no_disclosure(lines: list[str]) -> None:
    with patch("http.client.HTTPConnection", side_effect=AssertionError):
        rows = audit.public_rows(lines, "mock")
        result = audit.report(rows, "mock")
    assert result["outcomes"] == {"final": 164} and len(rows) == 54
    assert result["extraction"]["partial"]["on_vs_off"]["cells"]["both_correct"] == 20
    assert all(a["correct"] for r in rows for a in r["arms"].values())
    for name in ('"task"', '"answer"', '"run"', '"content"', '"prompt"', "private-test"):
        assert name not in json.dumps([rows, result])
    assert "private-test" not in str(lines)


def test_malformed_metadata_refuses_entire_batch(lines: list[str]) -> None:
    invalid = [lines[:-1], lines + lines[:1], lines[::-1]]
    for change in ({"seq": False}, {"build": "other"}, {"run": "0" * 32}, {"task": "other"},
                   {"plan": "modified"}, {"arm": "unknown"}, {"latency_ms": 0}, {"prompt_tokens": False},
                   {"reason": "truncated"}, {"answer": "not JSON"}, {"extra": 1}):
        invalid.append([json.dumps({**json.loads(lines[0]), **change}), *lines[1:]])
    cases = bank.design()
    with patch.object(audit, 'design', return_value=cases), patch.object(audit, 'judge', side_effect=AssertionError):
        for trace in invalid:
            with pytest.raises(ValueError):
                audit.public_rows(trace, 'mock')


def test_failure_denominators_and_strict_format(cases: tuple[bank.Case, ...], lines: list[str]) -> None:
    changed = list(lines)
    for i, record in enumerate(map(json.loads, lines)):
        case = next(c for c in cases if c.task.task_id == record['task'])
        if case.panel != 'condition':
            continue
        if record['arm'] == 'off':
            record.update(answer=json.dumps({'value': case.task.target}))
        elif record['arm'] == 'grammar':
            record.update(answer=None, reason='truncated')
        elif record['arm'] == 'schema':
            record.update(answer='', reason='invalid_json', completion_tokens=None)
        changed[i] = json.dumps(record)
    group = audit.report(audit.public_rows(changed, 'mock'), 'mock')['constraints']['condition']
    assert group['arms']['off']['conforming'] == group['arms']['off']['correct'] == 0
    assert group['arms']['schema']['completed'] == 4 and group['arms']['schema']['completion_tokens'] is None
    assert group['vs_off']['grammar']['unavailable'] == 4 and group['vs_off']['grammar']['delta_ms'] is None
    assert group['vs_off']['schema']['cells']['both_wrong'] == 4
    assert group['vs_off']['on']['cells']['gain'] == 4


def test_cli_default_offline_opt_in_exclusive_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / 'private.jsonl'
    args = ['experiment', '--collect', str(path), '--build', 'mock']
    send = Mock(side_effect=TimeoutError('private-error'))
    with patch.object(collector, 'local_qwen4', send):
        with patch.object(sys, 'argv', ['experiment']):
            collector.main()
        assert json.loads(capsys.readouterr().out)['calls'] == 164 and not send.called
        with patch.object(sys, 'argv', args), pytest.raises(SystemExit):
            collector.main()
        assert not path.exists() and not send.called
        with patch.object(sys, 'argv', args + ['--allow-local-qwen4']):
            collector.main()
            with pytest.raises(FileExistsError):
                collector.main()
        assert path.stat().st_mode & 0o777 == 0o600 and send.call_count == 164
        assert 'private-error' not in path.read_text()
        assert all(json.loads(line)['reason'] == 'timeout' for line in path.read_text().splitlines())


def test_same_shape_wrong_choice_is_not_a_gain(lines: list[str]) -> None:
    altered = []
    for record in map(json.loads, lines):
        value = json.loads(record['answer'])
        if record['arm'] == 'schema' and type(value) is dict and 'action' in value:
            record['answer'] = json.dumps({'action': 'stock' if value['action'] != 'stock' else 'history'})
        altered.append(json.dumps(record))
    result = audit.report(audit.public_rows(altered, 'mock'), 'mock')['constraints']['tool']
    assert result['arms']['schema']['conforming'] == 12
    assert result['arms']['schema']['correct'] == 0
    assert result['vs_on']['schema']['cells']['regression'] == 12


def test_public_artifact_recomputes_without_raw_answers(cases: tuple[bank.Case, ...]) -> None:
    rows = [json.loads(line) for line in (bank.DEST / "rows.jsonl").read_text().splitlines()]
    report = json.loads((bank.DEST / "results.json").read_text())
    assert audit.report(rows, report["build"]) == report
    assert len(rows) == 54 and sum(report["outcomes"].values()) == 164
    for case, row in zip(cases, rows, strict=True):
        assert row.keys() <= {"panel", "family", "stratum", "arms", "keyword_correct"}
        for arm in case.arms:
            result = row["arms"][arm]
            assert result.keys() <= {"correct", "reason", "latency_ms", "prompt_tokens", "completion_tokens", "shape"}
            assert (result["correct"] is None) == (result["reason"] not in ("invalid_json", "final"))
            assert result["reason"] != "invalid_json" or result["correct"] is False
    for panel, stats in report["constraints"].items():
        group = [row["arms"] for row in rows if row["panel"] == panel]
        for key in bank.ARMS:
            assert stats["arms"][key]["correct"] == sum(r[key]["correct"] is True for r in group)
        for baseline in ("off", "on"):
            for key, summary in stats["vs_" + baseline].items():
                pairs = [(r[baseline], r[key]) for r in group
                         if r[baseline]["correct"] is not None and r[key]["correct"] is not None]
                assert summary["comparable"] == len(pairs)
                assert summary["cells"]["gain"] == sum(not a["correct"] and b["correct"] for a, b in pairs)
                assert summary["cells"]["regression"] == sum(a["correct"] and not b["correct"] for a, b in pairs)
