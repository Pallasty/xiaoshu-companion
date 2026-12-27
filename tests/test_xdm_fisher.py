"""No weights, device, external dataset or service is required for the text experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from scripts import benchmark_xdm_fisher as f


def test_dual_ridge_matches_balanced_primal_and_abstains() -> None:
    x = np.array([[1., -1., 0.], [1., 1., 0.], [0., 1., 1.]])
    y = np.eye(2)[[0, 0, 1]]
    w = np.diag([.75, .75, 1.5])
    beta = np.linalg.solve(x.T @ w @ x + np.eye(3), x.T @ w @ y)
    held = np.random.default_rng(3).normal(size=(40, 3))
    targets = np.array(["a", "b"])[(held @ beta).argmax(axis=1)].tolist()
    assert f.ridge(x, ["a", "a", "b"], np.vstack([held, np.zeros(3)])) == targets + [""]
    with pytest.raises(ValueError):
        f.ridge(x, ["a"] * 3, held)


def test_fisher_first_and_second_moments() -> None:
    model = f.Mixture(np.ones(1), np.zeros((1, 1)), np.ones((1, 1)))
    expected = np.array([-np.sqrt(2.), np.sqrt(3. / np.sqrt(2.))])
    np.testing.assert_allclose(model.encode(np.array([[-2.]])), expected / np.linalg.norm(expected))
    np.testing.assert_array_equal(model.encode(np.empty((0, 1))), np.zeros(2))


def test_mixture_deterministic_and_permutation_invariant_encoding() -> None:
    x = np.random.default_rng(2).normal(size=(100, 5))
    a, b = f.Mixture.fit(x), f.Mixture.fit(x)
    np.testing.assert_allclose(a.posterior(x).sum(axis=1), 1.)
    np.testing.assert_allclose(a.encode(x[:10]), b.encode(x[9::-1]))
    np.testing.assert_allclose(np.linalg.norm(a.encode(x[:10])), 1.)
    with pytest.raises(ValueError):
        f.Mixture.fit(np.full((9, 4), np.nan))


def test_held_text_cannot_fit_vocabulary_or_mixture() -> None:
    train = ["today is Monday", "nice sunny day", "dog and cat", "snow in April"]
    model = f.r1.LinearTaskModel.fit(zip(train, ["x", "y", "x", "y"], strict=True), max_n=2)
    first = f.representations(model, train, ["cat", "火星"])
    second = f.representations(model, train, ["cat", "a lot of training words"])
    for name in first:
        np.testing.assert_array_equal(first[name][:-1], second[name][:-1])
        assert not first[name][-1].any()
    with pytest.raises(ValueError):
        f.representations(model, train, train[:1])


def test_sensitive_outcomes_and_agreement_are_not_accuracy() -> None:
    truth = ["HOME_READ", "NONE", "ACTION_REQUEST"]
    pred = ["PUBLIC_LOOKUP", "ACTION_REQUEST", ""]
    result = f.score(pred, truth, tool=True)
    assert result["private_to_public"] == result["false_action"] == result["missed_action"] == 1
    assert result["abstain"] == 1 and result["correct"] == 0
    assert f.overlap(["a", "b", "b", "a"], ["a", "a", "b", "b"], ["a"] * 4) == {
        "both_correct": 1, "ridge_only": 1, "qwen_only": 1, "both_wrong": 1, "same_wrong": 1}


def test_frozen_light_report_replays() -> None:
    report = Path(__file__).resolve().parents[1] / "benchmarks/xdm_r3d2c_plus/fisher.json"
    assert f.benchmark() == json.loads(report.read_bytes())
