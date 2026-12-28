"""D3D2B2 invariants with synthetic streams. Never connect to the live endpoint."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from typing import Any
from unittest.mock import patch

import pytest

from scripts import benchmark_xdm_r4d3d2b2 as audit
from scripts import xdm_r4d3d2b2 as routes
from scripts.collect_xdm_r4d3d2a import capture
from scripts.xdm_r4d3d2a import partitions


@pytest.fixture(scope="module")
def lines() -> list[str]:
    pairs, _ = audit.frozen_design()
    cases = {c.task.prompt: c for c in partitions()["development"]}

    def send(body: dict[str, Any]) -> dict[str, Any]:
        case = cases[body["messages"][0]["content"]]
        on = body["chat_template_kwargs"]["enable_thinking"]
        msg = {"role": "assistant", "content": case.good if on else case.bad}
        return {"model": "qwen4", "choices": [{"finish_reason": "stop", "message": msg}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30 if on else 7}}

    records = []
    for line in capture(pairs, "development", "mock", "c" * 32, send):
        data = json.loads(line)
        data["observation"]["latency_ms"] = 100 if data["observation"]["effort"] == "off" else 300
        records.append(json.dumps(data))
    return records


def test_frozen_groups_and_prior_rules() -> None:
    pairs, repeated = audit.frozen_design()
    assert len(repeated) == 8 and len(pairs) == 64
    assert set(Counter((p.task.family, p.first) for p in pairs).values()) == {4}
    assert Counter(p.first for p in pairs if p.task.task_id in repeated) == {"off": 8}
    # The new run's repeated prompts all happen to be off-first. Do not infer an order effect.
    old = json.loads((audit.ROOT / "benchmarks/xdm_r4d3d2b1/results.json").read_text())
    gains = [r for r in old["rows"] if r["cell"] == "gain"]
    assert routes.FAMILY_ON == {r["family"] for r in gains}
    assert routes.BUDGET_ON == {r["family"] for r in gains if r["on"]["latency_ms"] - r["off"]["latency_ms"] <= 4500}


def test_public_contract_is_not_a_correctness_oracle() -> None:
    for case in partitions()["development"]:
        assert routes.conforms(case.task.family, case.good)
    assert routes.conforms("condition", "false") and not routes.conforms("condition", "0")
    assert routes.conforms("math", "999.1") and not routes.conforms("math", "true")
    assert not routes.conforms("math", '{"value": 42}')
    assert routes.conforms("tool", '{"action":"history","site":"wrong","ticket":"wrong"}')
    assert not routes.conforms("tool", '{"action":"delete","site":"a","ticket":"b"}')
    assert not routes.conforms("structure", '{"from":true,"to":2}')
    assert not routes.conforms("plan", '["A","A"]')
    assert routes.conforms("plan", '[]')
    assert not routes.conforms("extraction", '["P7"]')
    assert routes.conforms("evidence", '{"reject":true}')
    assert not routes.conforms("evidence", '{"reject":1}')
    assert not routes.conforms("dag", '{"nodes":[[]],"edges":[],"output":"x"}')
    assert not routes.conforms("tool", 'NaN')
    with pytest.raises(ValueError):
        routes.select("oracle", "condition", False)


def test_baseline_costs_and_no_private_fields(lines: list[str]) -> None:
    with patch("http.client.HTTPConnection", side_effect=AssertionError):
        rows = audit.public_rows(iter(lines), "mock")
        report = audit.report(rows, "mock")
    assert [report[k]["cells"]["gain"] for k in ("all", "new", "repeat")] == [64, 56, 8]
    assert all(row.keys() == {"cohort", "family", "cell", "first", "off", "on"} for row in rows)
    for row in rows:
        for effort in ("off", "on"):
            assert row[effort].keys() == {"correct", "reason", "diagnostic", "conforms", "latency_ms",
                                          "prompt_tokens", "completion_tokens"}
    assert "c" * 32 not in json.dumps([rows, report])
    stats = report["all"]["baselines"]
    assert stats["always_off"]["correct"] == 0 and stats["always_on"]["correct"] == 64
    assert stats["oracle"]["correct"] == 64
    assert stats["family"]["correct"] == 24 and stats["budget"]["correct"] == 16
    cascade = stats["contract_first"]
    assert cascade["on"] == 24 and cascade["requests"] == 88
    assert cascade["latency_ms"] == 64 * 100 + 24 * 300
    assert cascade["completion_tokens"] == 64 * 7 + 24 * 30
    assert cascade["latency_ms"] - stats["family"]["latency_ms"] == 24 * 100


def test_route_invariance_and_oracle_tie_break(lines: list[str]) -> None:
    rows = audit.public_rows(lines, "mock")
    old = routes.compare(rows)
    for row in rows:
        row["off"]["correct"] = True
        row["cell"] = "both_correct"
        row["on"]["conforms"] = False
        row["on"]["latency_ms"] = row["off"]["latency_ms"]
    tied = routes.compare(rows)
    for policy in set(routes.POLICIES) - {"oracle"}:
        assert tied[policy]["on"] == old[policy]["on"]
    assert tied["oracle"]["on"] == 0
    rows[0]["on"]["latency_ms"] -= 1
    assert routes.compare(rows)["oracle"]["on"] == 1


def test_missing_metrics_and_failures_do_not_become_wrong_answers(lines: list[str]) -> None:
    altered = list(lines)
    record = json.loads(altered[0])
    record["reason"] = "timeout"
    record["observation"].update(status="timeout", answer=None)
    altered[0] = json.dumps(record)
    altered[2] = json.dumps({**json.loads(altered[2]), "completion_tokens": None})
    result = audit.report(audit.public_rows(altered, "mock"), "mock")["all"]
    assert result["paired"]["n"] == 63 and result["cells"]["unavailable"] == 1
    assert result["review_flags"] == ["missing_completion_tokens", "timeout"]
    assert all("unavailable" not in errors for errors in result["errors"].values())
    assert all(s["n"] == 63 for s in result["baselines"].values())
    assert sum(result["baselines"][f"always_{e}"]["token_records"] for e in ("on", "off")) == 125
    assert routes.compare([])["always_off"]["completion_tokens"] is None


def test_reject_wrong_batch_cohort_and_cell(lines: list[str]) -> None:
    for bad in (lines[:16], lines[:-1], lines + lines[:1], lines[::-1]):
        with pytest.raises(ValueError):
            audit.public_rows(bad, "mock")
    rows = audit.public_rows(lines, "mock")
    for key in ("first", "cell", "cohort", "family"):
        altered = deepcopy(rows)
        altered[0][key] = "other"
        with pytest.raises(ValueError):
            audit.report(altered, "mock")
    with patch.dict(audit.PINS, {"scripts/benchmark_xdm_r4d3d2b1.py": "modified"}), pytest.raises(ValueError):
        audit.frozen_design()


def test_checked_artifact_rebuild_and_independent_costs() -> None:
    root = audit.ROOT / 'benchmarks/xdm_r4d3d2b2'
    rows = [json.loads(line) for line in (root / 'pairs.jsonl').read_text().splitlines()]
    result = json.loads((root / 'results.json').read_text())
    assert audit.report(rows, result['build']) == result
    for name, n in (("all", 64), ("new", 56), ("repeat", 8)):
        group = [r for r in rows if name == "all" or r["cohort"] == name]
        assert len(group) == n
        valid = [r for r in group if r["off"]["correct"] is not None and r["on"]["correct"] is not None]
        assert len(valid) == result[name]["paired"]["n"]
        assert sum(result[name]["cells"].values()) == n
        stats = result[name]["baselines"]
        for key, s in stats.items():
            assert s["n"] == len(valid) and s["correct"] == (
                stats["always_off"]["correct"] + s["gains_vs_off"] - s["losses_vs_off"]
            )
            assert s["requests"] == len(valid) + (s["on"] if key == "contract_first" else 0)
            assert s["correct"] <= stats["oracle"]["correct"]
        assert stats["oracle"]["correct"] == sum(any(r[e]["correct"] for e in ("off", "on")) for r in valid)
        assert stats["contract_first"]["latency_ms"] == sum(
            r["off"]["latency_ms"] + (0 if r["off"]["conforms"] else r["on"]["latency_ms"]) for r in valid
        )
        for policy, families in (("family", {"math", "condition", "extraction"}), ("budget", {"condition", "extraction"})):
            chosen = [r["on" if r["family"] in families else "off"] for r in valid]
            assert stats[policy]["correct"] == sum(a["correct"] for a in chosen)
            assert stats[policy]["latency_ms"] == sum(a["latency_ms"] for a in chosen)
