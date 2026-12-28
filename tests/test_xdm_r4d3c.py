"""Independent checks of split isolation, calibration tails and advisory-only gates."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4d3c as bench
from scripts.xdm_r4d2 import Slot
from scripts.xdm_r4d2d import OFF, ON
from scripts.xdm_r4d3c import Calibration, Method, Reserve, Sample, Split, Workload, _q95
from server.session_kernel import TurnScope


def records(split: Split) -> tuple[Sample, ...]:
    return tuple(r.sample for r in bench.partitions()[split])


def test_report_replay_no_dispatch() -> None:
    with patch.object(TurnScope, "issue", side_effect=AssertionError), patch.object(
        TurnScope, "claim", side_effect=AssertionError
    ):
        report = bench.report()
    assert report["contract_pass"]
    assert report == json.loads((bench.ROOT / "benchmarks/xdm_r4d3c/results.json").read_text())
    for split in (Split.DEVELOPMENT, Split.EVALUATION, Split.STRESS):
        rows = report["results"][split.value]["methods"]
        assert len(rows) == 6
        for row in rows.values():
            assert row["n"] == 2 * report["partitions"][split.value]["pairs"]
            assert row["tp"] + row["fn"] == rows["zero"]["tp"] + rows["zero"]["fn"]
            assert row["fp"] <= rows["zero"]["fp"] and row["fn"] >= rows["zero"]["fn"]
            assert row["loss_3fp_fn"] == 3 * row["fp"] + row["fn"]


def test_split_isolation_and_paired_labels() -> None:
    splits = bench.partitions()
    identities = [(r.sample.work.slot, r.sample.work.queue_ms) for rows in splits.values() for r in rows]
    assert len(set(identities)) == len(identities) == 1216
    for split, size in bench.SIZES.items():
        for slot in bench.SLOTS:
            group = [r.sample for r in splits[split] if r.sample.work.slot is slot]
            assert len(group) == size * 2 and sum(s.work.queue_ms <= 2000 for s in group) == size
    training = records(Split.FIT)
    calibration = records(Split.CALIBRATION)
    for wrong in (Split.DEVELOPMENT, Split.EVALUATION, Split.STRESS):
        with pytest.raises(ValueError):
            Calibration.fit(training, records(wrong))
    with pytest.raises(ValueError):
        Calibration.fit(training, (replace(training[0], split=Split.CALIBRATION),))
    with pytest.raises(ValueError):
        Calibration.fit(training + training, calibration)


def test_evaluation_labels_cannot_change_training_or_decisions() -> None:
    data = bench.partitions()
    before = bench.report()
    for split in (Split.DEVELOPMENT, Split.EVALUATION):
        data[split] = tuple(replace(r, sample=replace(r.sample, off_ms=1, on_ms=1)) for r in data[split])
    with patch.object(bench, "partitions", return_value=data):
        after = bench.report()
    assert before["calibration_ms"] == after["calibration_ms"]
    for method, old in before["results"]["evaluation"]["methods"].items():
        new = after["results"]["evaluation"]["methods"][method]
        assert old["mean_margin_ms"] == new["mean_margin_ms"]
        assert new["tp"] == old["tp"] + old["fp"] and new["fp"] == 0
        assert new["fn"] == old["fn"] + old["tn"] and new["tn"] == 0


def test_group_tail_rank_and_separate_residual_correction() -> None:
    # 64 samples: ceil(0.95*65) = 62, the third largest, with no interpolation.
    assert _q95(list(range(64))) == 61
    with pytest.raises(ValueError):
        _q95([])
    fit = records(Split.FIT)
    rows = records(Split.CALIBRATION)
    model = Calibration.fit(fit, rows)
    shifted = Calibration.fit(fit, tuple(replace(s, off_ms=s.off_ms + 80) for s in rows))
    assert shifted.coefficients == model.coefficients
    for slot in bench.SLOTS:
        for key in (OFF, ON):
            group = [s for s in rows if s.work.slot is slot]
            errors = [s.residual(key) - round(float(np.dot(model.coefficients, s.work.features(key)))) for s in group]
            assert model.corrections[slot, key] == sorted(errors)[61]
            assert model.quantiles[slot, key] == sorted(s.residual(key) for s in group)[61]
            assert shifted.corrections[slot, key] - model.corrections[slot, key] == (80 if key == OFF else 0)


def test_ridge_uses_unpenalized_intercept_and_signed_calibration() -> None:
    def constant(split: Split, first: int, residual: int) -> tuple[Sample, ...]:
        rows = []
        for queue in range(first, first + 64):
            work = Workload(Slot.READY, queue, 0)
            rows.append(Sample(split, work, 620 + queue + residual, 2220 + queue + residual))
        return tuple(rows)

    model = Calibration.fit(constant(Split.FIT, 0, 100), constant(Split.CALIBRATION, 100, -30))
    np.testing.assert_allclose(model.coefficients, (100, 0, 0, 0, 0, 0, 0), atol=1e-8)
    assert model.corrections[Slot.READY, ON] == -130
    assert model.reserve(Method.RIDGE, Workload(Slot.READY, 300, 0), ON).ms == 0


def test_sparse_groups_outliers_and_solver_errors_have_distinct_fallbacks() -> None:
    rows = records(Split.CALIBRATION)
    training = records(Split.FIT)
    work = Workload(Slot.READY, 100, 0)
    sparse = Calibration.fit(training, rows[:31])
    for method in (Method.GROUP, Method.RIDGE):
        assert sparse.reserve(method, work, OFF) == Reserve(1000, "sparse_group")
        outside = Workload(Slot.EMPTY, 4001, 0)
        assert sparse.reserve(method, outside, OFF) == Reserve(2206, "out_of_domain")
    weak = Calibration.fit(training[:63], rows[:32])
    assert weak.reserve(Method.RIDGE, work, ON) == Reserve(weak.quantiles[Slot.READY, ON], "group_fallback")
    with patch.object(np.linalg, "solve", side_effect=np.linalg.LinAlgError):
        failed = Calibration.fit(training, rows)
    for model in (failed, replace(failed, coefficients=(float("nan"),) * 7),
                  replace(failed, coefficients=(1e9,) * 7)):
        assert model.reserve(Method.RIDGE, work, OFF) == Reserve(1000, "invalid_prediction")


def test_screen_keeps_deadline_equality_and_cannot_extend_or_mutate_d3() -> None:
    model = Calibration.fit((), ())
    for queue, keep in ((130, {OFF}), (131, set())):
        work = Workload(Slot.READY, queue, 0)
        decision = bench._advice(work, 120, 1)
        assert model.screen(decision, Method.FIXED, work) == keep
        assert decision.choice == OFF and len(decision.scores) == 1
        assert model.screen(decision, Method.ZERO, work) == {OFF}
        with pytest.raises(ValueError):
            model.screen(decision, Method.FIXED, replace(work, queue_ms=queue + 1))
    cold = Workload(Slot.EMPTY, 1, 0)
    denied = bench._advice(cold, 120, 1)
    assert not denied.scores and all(not model.screen(denied, m, cold) for m in Method)


def test_invalid_data_and_rounding() -> None:
    for args in ((Slot.BLOCKED, 0, 0), (Slot.READY, True, 0), (Slot.EMPTY, -1, 0),
                 (Slot.LOADING, 0, 0), (Slot.READY, 0, 1)):
        with pytest.raises(ValueError):
            Workload(*args)
    work = Workload(Slot.READY, 1, 0)
    model = Calibration.fit((), ())
    assert model.reserve(Method.PROPORTIONAL, work, OFF).ms == 63
    assert model.reserve(Method.HYBRID, work, OFF).ms == 250
    with pytest.raises(ValueError):
        model.reserve(Method.RIDGE, work, "unknown")
    with pytest.raises(ValueError):
        Sample(Split.FIT, work, False, 5)


def test_full_evaluation_confusion_against_independent_nominal_costs() -> None:
    data = bench.partitions()
    model = Calibration.fit(tuple(r.sample for r in data[Split.FIT]),
                            tuple(r.sample for r in data[Split.CALIBRATION]))
    actual = bench.evaluate(model, data[Split.EVALUATION])["methods"]
    for method in Method:
        totals = dict.fromkeys(("tp", "fp", "fn", "tn", "covered"), 0)
        for case in data[Split.EVALUATION]:
            s = case.sample
            cold_ms = {Slot.READY: 0, Slot.LOADING: 0, Slot.EMPTY: 4200, Slot.RELEASING: 4200}[s.work.slot]
            for key, compute, observed in ((OFF, 600, s.off_ms), (ON, 2200, s.on_ms)):
                duration = compute + 20 + cold_ms + s.work.transition_ms + s.work.queue_ms
                duration += model.reserve(method, s.work, key).ms
                totals["covered"] += int(observed <= duration)
                end = min(130, case.now + case.horizon) * 1000
                predicted = case.now * 1000 + duration <= end
                feasible = case.now * 1000 + observed <= end
                totals[{(True, True): "tp", (True, False): "fp", (False, True): "fn",
                        (False, False): "tn"}[predicted, feasible]] += 1
        assert all(actual[method.value][k] == v for k, v in totals.items())
