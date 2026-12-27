"""Reject invalid working-set evidence without running a GGUF or touching page caches."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r3d2c_plus as d


def trace(mode: str) -> list[list[int]]:
    result = []
    for i, n in enumerate([16] * 130 + [2, 16, 36, 2]):
        fresh = 100 if not i else 0
        needed = min(n * 16, 100)
        hints = {"cap": min(fresh, 64), "off": 0}.get(mode, needed)
        result.append([n, 4096, 136, n * 16, needed, 100, needed, fresh, 100, hints])
    return result


@pytest.mark.parametrize("mode", d.MODES)
def test_page_request_shape_hint_coverage_and_audit_exclusion(mode: str) -> None:
    summary = d.page_stats(mode, trace(mode), [16] * 130)
    assert summary["unique_pages"] == 100 and summary["heads"] == 16
    assert summary["lookups"] == 130 * 256 and summary["curve_pages"] == [100] * 5
    assert summary["hint_pages"] == {"off": 0, "cap": 64}.get(mode, 13000)


@pytest.mark.parametrize(("field", "value"), [(0, 15), (1, 0), (2, 42), (3, 257), (4, 0),
                                              (5, 1010), (6, 1), (7, 1), (8, 99), (9, 65)])
def test_trace_corruption_is_rejected(field: int, value: int) -> None:
    pages = trace("cap")
    pages[3][field] = value
    with pytest.raises(ValueError):
        d.page_stats("cap", pages, [16] * 130)


def test_both_rounds_must_dominate_their_own_controls() -> None:
    rounds = [{mode: dict(peak_kib=9, first_prefill_ms=5, p95_ms=4) for mode in d.MODES} for _ in range(2)]
    for run in rounds:
        run["off"]["p95_ms"] -= 1
        run["cap"]["peak_kib"] -= 1
    rounds[1]["cap"]["first_prefill_ms"] += 1
    assert d.candidates(rounds) == ["off"]
    with pytest.raises(ValueError):
        d.candidates(rounds[:1])
    with pytest.raises(ValueError):
        d.report([])


def test_no_mode_leaks_or_prompt_substitution() -> None:
    cmd = ["--clearenv", "--chdir", "/"]
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "{}", "")) as call:
        for mode in d.MODES:
            d.run_arm(cmd, mode)
            args = call.call_args.args[0]
            assert args[args.index("XDM_WS") + 1] == mode and len(cmd) == 3
            assert "XDM_D2C_SKIP" in args and "XDM_PREFIX_16" in args and "XDM_D2C_DEMAND" in args
            texts = json.loads(call.call_args.kwargs["input"])["texts"]
            assert len(texts) == 130 and texts[1] == texts[121] and texts[-8:] == d.LONG * 2
        with pytest.raises(ValueError):
            d.run_arm(cmd, "unrestricted")


def test_checked_report_pairs_and_gate() -> None:
    report = json.loads((d.ROOT / "qwen4.json").read_bytes())
    previous = json.loads((d.base.ROOT / "qwen4.json").read_bytes())
    light = json.loads((d.ROOT / "fisher.json").read_bytes())
    assert previous["paired_sha256"] == report["d2c_sha256"]
    assert d.candidates(report["rounds"]) == report["replicate_only"]
    for key, paired in report["paired_light"].items():
        ref = light["results"][key]["heads"]["tfidf_ridge"]
        assert paired["both_correct"] + paired["ridge_only"] == ref["correct"]
        assert paired["both_correct"] + paired["qwen_only"] == previous["correct"][key]
        assert ref["correct"] + paired["qwen_only"] + paired["both_wrong"] == ref["held"]
        assert paired["same_wrong"] <= paired["both_wrong"]
    for run in report["rounds"]:
        for mode, record in run.items():
            assert record["bindings"] == 356 and (record["warm_ms"] > 0) == (mode == "warm")
            assert record["minor_faults"][1] == sum(record["minor_after_load"])
            assert record["major_faults"][1] == sum(record["major_after_load"])
            assert len(record["curve"]["pss_kib"]) == len(report["milestones"])
        assert run["off"]["hint_pages"] == 0 < run["cap"]["hint_pages"] < run["native"]["hint_pages"]
        assert run["native"]["hint_pages"] == report["stats"]["page_requests"]
