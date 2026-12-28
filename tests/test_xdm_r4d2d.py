"""Independent checks for offline timing and promotion counterfactuals."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4d2d as bench
from scripts.xdm_r4c3c import Operation
from scripts.xdm_r4d1 import Match, Path
from scripts.xdm_r4d2 import Slot
from scripts.xdm_r4d2d import EFFORTS, OFF, ON, Churn, Confusion, Promotion, candidates
from server.session_kernel import TurnScope


def test_report_replay_and_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        report = bench.report()
    assert report["contract_pass"]
    assert report == json.loads((bench.ROOT / "benchmarks/xdm_r4d2d/results.json").read_text())
    assert all(row["hard_excluded"] == 13 for row in report["paired"].values())


def test_accuracy_counts_ignore_hard_denials_and_reject_out_of_scope() -> None:
    score = Confusion()
    score.score(frozenset(), frozenset(), frozenset())
    assert score.total == 0
    score.score(EFFORTS, frozenset((OFF,)), frozenset((ON,)))
    assert score == Confusion(tp=0, fp=1, fn=1, tn=0)
    score.score(EFFORTS, frozenset((ON,)), frozenset((ON,)))
    assert score == Confusion(1, 1, 1, 1)
    with pytest.raises(ValueError):
        score.score(frozenset(), EFFORTS, frozenset())
    with pytest.raises(ValueError):
        Churn().observe(ON, ON, frozenset((OFF,)))


def test_trial_does_not_count_executor_or_error_outputs_as_predictions() -> None:
    bad = Path((("a", "mean"), ("b", "freehand_cli:high")), 1, 1, 0)
    for result in (Match("", (bad,)), Match("snapshot_expired"), Match("no_candidate", (bad,)), Match("")):
        with pytest.raises(ValueError):
            candidates(result)
    assert candidates(Match("no_candidate")) == frozenset()


def test_fixed_baseline_keeps_slot_and_memory_gates_and_constant_time() -> None:
    trial = bench.Trial(Operation.SPAN, 0, fixed=True)
    for i, (slot, free, seconds, expected) in enumerate((
        (Slot.READY, 8192, 4, set()), (Slot.EMPTY, 8192, 5, {OFF}),
        (Slot.EMPTY, 8192, 7, EFFORTS), (Slot.READY, 4096, 8, {OFF}),
        (Slot.BLOCKED, 8192, 8, set()),
    )):
        snap = replace(bench.BASE, version=i + 1, slot=slot, reserved_mib=8192-free,
                       queue_ms=5000, valid_through=120+seconds)
        assert trial.predict(snap) == expected
        assert snap.queue_ms == 5000 and snap.slot is slot


def test_posthoc_labels_cannot_change_admissions() -> None:
    before = bench.paired(False, 250)
    trace = bench._trace
    with patch.object(bench, "_trace", side_effect=lambda name: ((f, (1, 1)) for f, _ in trace(name))):
        after = bench.paired(False, 250)
    assert before.frames == after.frames
    assert before.missed_deadline > 0 and after.missed_deadline == 0
    assert after.paths.tp == before.paths.tp + before.paths.fp


def test_bias_matrix_against_independent_integer_inequalities() -> None:
    result = bench.sensitivity()
    # Compare unrounded ratios by cross multiplication, not the benchmark's ceil rule.
    for margin, row in result.items():
        for bias, cell in row.items():
            expected = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
            for base, delay, wait, horizon in product((620, 2220), (0, 1300, 4200, 5700),
                                                       (0, 300, 3000), range(1000, 12001, 1000)):
                duration = base + delay + wait
                admit = duration + int(margin) <= horizon
                fits = duration * (100 + int(bias)) <= horizon * 100
                expected[{(True, True): "tp", (True, False): "fp", (False, True): "fn",
                          (False, False): "tn"}[admit, fits]] += 1
            assert cell == expected


def test_promotion_exhaustive_short_traces_never_hold_ineligible_effort() -> None:
    for stream in product((frozenset(), frozenset({OFF}), frozenset({ON}), EFFORTS), repeat=5):
        for delay in (1, 2, 3):
            chooser = Promotion(delay)
            previous = None
            for i, available in enumerate(stream):
                choice = chooser.choose(available)
                if len(available) <= 1:
                    assert choice == next(iter(available), None)
                else:
                    window = stream[max(0, i + 1 - delay):i + 1]
                    ready = len(window) == delay and all(ON in a for a in window)
                    assert choice == (ON if previous == ON or ready else OFF)
                previous = choice
    for invalid in (True, -1, 0, 1.5):
        with pytest.raises(ValueError):
            Promotion(invalid)


def test_stability_records_recovery_cost_not_just_switch_reduction() -> None:
    result = bench.stability()
    for name in ("memory", "queue"):
        assert result[name]["1"]["switches"] == 19
        assert result[name]["2"]["switches"] == 0
        assert result[name]["2"]["delayed_on"] == 10
    interrupted = result["interruptions"]
    assert all(s["gaps"] == 4 and s["stops"] == 3 and s["starts"] == 4 for s in interrupted.values())
    assert interrupted["2"]["switches"] > interrupted["1"]["switches"]
