"""C9 relation semantics, paired budgets, evidence controls and withdrawal tests."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c9 as study
from scripts import xdm_crosscheck as verification
from scripts.xdm_evidence import Role
from scripts.xdm_offset_control import diagnostic
from scripts.xdm_parent import binary
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_relations import (
    FEATURES, FINAL, FIT, WORLDS, Experts, gradients, inputs, scoped, table, targets, training_mac,
)
from scripts.xdm_relearn import bind, correct, from_views, pollute
from scripts.xdm_residual import Network


@pytest.fixture(scope='module')
def root() -> Network:
    return study.rebuild(41)


def test_bank_semantics_and_controls() -> None:
    bank = table('relations', 41)
    for row, x in zip(bank, ALL, strict=True):
        expected = []
        for i, j in combinations(range(4), 2):
            a, b = x[i], x[j]
            expected.extend((a and b, a or b, a != b, a and not b, b and not a))
        assert row.tolist() == expected
    other = table('shuffle', 41)
    assert not np.array_equal(bank, other) and sorted(bank.tolist()) == sorted(other.tolist())
    assert not table('raw', 41).any()
    assert set(training_mac(f) for f in FEATURES) == {10137600}
    assert set(FIT).isdisjoint(FINAL) and set(FIT + FINAL) == set(ALL)
    assert len(FIT) == 9 and len(FINAL) == 7
    assert set(verification.POOL + verification.INITIAL) == set(FIT)


def test_old_gate_separate_mask_and_starting_outputs(root: Network) -> None:
    old = np.pad(binary(5), ((0, 0), (0, 3)))
    x = scoped(FINAL)
    for feature in FEATURES:
        for mode in ('joint', 'separate'):
            model = Experts.initialize(feature, 41, mode)
            visible, features = inputs(x, feature, 41, mode)
            assert np.array_equal(features[::2], features[1::2]) == (mode == 'separate')
            assert np.allclose(model.logits(root, x), root.logits(visible), atol=1e-12, rtol=0)
            model.parameters[-1][:] = 50
            assert np.allclose(model.logits(root, old), root.logits(old), atol=1e-12, rtol=0)
            muted = replace(model, isolate=True)
            assert np.allclose(muted.logits(root, old), root.logits(old), atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        Experts.initialize('raw', 41, 'separate').train(root, targets(FIT))


def test_independent_batch_gradient() -> None:
    rng = np.random.default_rng(18)
    x = rng.normal(size=(6, 5))
    offset = rng.normal(size=(6, 4))
    params = tuple(rng.normal(size=shape) for shape in ((2, 5, 3), (2, 1, 3), (2, 3, 4), (2, 1, 4)))
    truth = np.eye(4)[rng.integers(0, 4, (2, 6))]

    def loss() -> float:
        w, b, v, bias = params
        z = offset + np.tanh(x @ w + b) @ v + bias
        return float((np.logaddexp.reduce(z, axis=2) - (truth * z).sum(axis=2)).sum() / len(x))

    for p, g in zip(params, gradients(params, x, offset, truth), strict=True):
        for index in np.ndindex(p.shape):
            origin = p[index]
            p[index] = origin + 1e-5
            pos = loss()
            p[index] = origin - 1e-5
            neg = loss()
            p[index] = origin
            assert g[index] == pytest.approx((pos - neg) / 2e-5, abs=1e-8)


def test_training_isolation_and_readout_only(root: Network) -> None:
    model = Experts.initialize('relations', 41, 'separate')
    labels = targets(FIT, joint=False)
    clean = model.train(root, labels)
    labels[0, :2] = 0
    contaminated = model.train(root, labels)
    assert not np.array_equal(clean.parameters[-1][0], contaminated.parameters[-1][0])
    local = contaminated.train(root, targets(FIT, joint=False), readout_only=True)
    for i, p in enumerate(contaminated.parameters):
        np.testing.assert_array_equal(p[1:], clean.parameters[i][1:])
        assert not p.flags.writeable
        if i < 2:
            np.testing.assert_array_equal(p, local.parameters[i])
    assert not model.parameters[-1].any()


def test_identification_and_independent_second_opinion() -> None:
    for world in WORLDS:
        fit = tuple(Observation(x, world.answer(x)) for x in FIT)
        assert verification.consistent(fit) == (world,)
    assert verification.collect(WORLDS[0], 'independent', True, False) == ((WORLDS[0],), 0, False, False)
    world = WORLDS[1]
    original = verification.collect(world, 'none', False, False)[0]
    conflict = verification.collect(world, 'independent', True, False)
    assert conflict == (original, 2, False, True)
    assert verification.collect(world, 'decline', True, False) == (original, 2, False, False)
    assert verification.collect(world, 'echo', True, False)[0] == verification.collect(world, 'immediate', True, True)[0]
    assert verification.collect(world, 'independent', False, False)[0] != original
    assert world not in verification.collect(world, 'independent', True, True)[0]


def test_withdrawal_cannot_be_bypassed_by_rebinding_old_claim(root: Network) -> None:
    rows = [pollute(w) for w in WORLDS]
    dirty = from_views([r.original for r in rows])
    clean = targets(FIT, joint=False)
    np.testing.assert_array_equal((dirty != clean).sum(axis=1), np.full(len(WORLDS), 2))
    trained = Experts.initialize('relations', 41, 'separate').train(root, dirty)
    revised = [correct(r, trained, i) for i, r in enumerate(rows)]
    np.testing.assert_array_equal(from_views(revised), clean)
    r = rows[0]
    assert r.ledger.get(r.victim.key, Role.RULE, at=r.ledger.now, known=r.ledger.now).ref.revision == 3
    with pytest.raises(ValueError):
        bind(r.ledger, r.original, 'old', trained, 0)
    with pytest.raises(ValueError, match='cannot rebind'):
        bind(r.ledger, revised[0], 'mislabeled', trained, 0)
    with pytest.raises(ValueError, match='cannot rebind'):
        bind(r.ledger, revised[0], 'warm', trained.train(root, clean), 0)
    with pytest.raises(ValueError):
        correct(r, trained, 0)


def test_campaign_and_negative_controls() -> None:
    report = study.benchmark()
    assert study.render(report) + '\n' == (study.ROOT / 'results.json').read_text()
    assert report['program'] == {'total': 126, 'unknown': 0, 'wrong': 0, 'outside_wrong': 18}
    for m, result in report['methods'].items():
        assert result['host']['missed_veto'] == result['old_lost'] == result['bad_intercepts'] == 0
        if m.endswith('_separate'):
            assert result['raw']['missed_veto'] == 378
        assert len(report['traces'][m]) == 54
    assert report['methods']['wide_joint']['host']['wrong'] == 28
    assert report['methods']['relations_joint']['host']['wrong'] == 57
    assert report['repair']['rebuild']['parameter_matches'] == 54
    for name in ('stale', 'local', 'warm'):
        assert report['repair'][name]['parameter_matches'] == 0
    assert report['repair']['local']['fit_errors'] == report['repair']['warm']['fit_errors'] == 0
    rates = report['confirmation']
    assert rates['independent']['wrong'] == 22 < rates['echo']['wrong'] == rates['immediate']['wrong'] == 110
    for row in rates.values():
        assert row['determined'] + row['unknown'] == 25 * 18 * 7


def test_isolated_offset_control() -> None:
    output = diagnostic()
    assert output == json.loads((study.ROOT / 'offset.json').read_text())
    for f in ('raw', 'relations', 'wide'):
        assert output[f]['isolated']['old_lost'] == 0
        assert sum(output[f]['isolated_vs_inherited'].values()) == 54
