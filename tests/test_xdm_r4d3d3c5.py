"""Offline C5: order witnesses, gradient isolation, continual learning and rollback."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c5 as study
from scripts import xdm_reversal as reversal
from scripts.xdm_consolidation import Rehearsal, Verdict, judge
from scripts.xdm_residual import Block, Growth, Network, Strategy, gradients, learn, prune
from scripts.xdm_revision import SIZES, Census, direct, encode, oracle, representatives


@pytest.fixture(scope='module')
def root() -> Network:
    return study.rebuild(42)


@pytest.mark.parametrize(('left', 'right'), [('XY', 'YX'), ('SUR', 'SRU'), ('SUXR', 'SURX')])
def test_order_witnesses(left: str, right: str) -> None:
    a, b = (s.ljust(64, 'N') for s in (left, right))
    assert encode(a, 3, unordered=True) == encode(b, 3, unordered=True)
    assert encode(a, 3) != encode(b, 3) and oracle(a)[1] != oracle(b)[1]


def test_scope_renewal_and_census_alignment() -> None:
    for stream, target in [('HYXD', 1), ('HYX', 0), ('SHUR', 3), ('SURP', 3), ('SURPp', 0),
                           ('SURW', 2), ('SURWw', 0), ('SURX', 3), ('SURXU', 3), ('SURXC', 3)]:
        state, answer = oracle(stream)
        assert answer == target and encode(stream, 3) == state
        assert direct(np.array([state], dtype=np.float64))[0] == target
    for stream, lesson in [('Y', 1), ('R', 2), ('X', 0), ('?', 3), ('N' * 65, 1)]:
        with pytest.raises(ValueError):
            encode(stream, lesson)
    previous = Census.make(0, 'fit')
    for i in range(1, 4):
        fit, test = Census.make(i, 'fit'), Census.make(i, 'test')
        assert len(fit.x) == SIZES[i] and fit.x[SIZES[i - 1]:, i + 4].all()
        np.testing.assert_array_equal(fit.x, test.x)
        np.testing.assert_array_equal(fit.x[:len(previous.x)], previous.x)
        np.testing.assert_array_equal(fit.y[:len(previous.y)], previous.y)
        assert all(len(s) == 64 for s in representatives(i, long=True))
        previous = fit


def test_gate_gradient_central_difference() -> None:
    rng = np.random.default_rng(42)
    block = Block(5, rng.normal(size=(8, 3)), rng.normal(size=3), rng.normal(size=(3, 4)), rng.normal(size=4))
    x = rng.integers(0, 2, (12, 8)).astype(np.float64)
    y = rng.integers(0, 4, len(x))
    offset = rng.normal(size=(len(x), 4))

    def loss() -> float:
        z = block.logits(x) + offset
        return float(np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(x)), y]))

    for p, g in zip(block.parameters, gradients(block, x, y, offset), strict=True):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + 1e-5
            plus = loss()
            p[idx] = old - 1e-5
            minus = loss()
            p[idx] = old
            assert (plus - minus) / 2e-5 == pytest.approx(g[idx], abs=1e-8)
    x[:, 5] = 0
    assert all(not g.any() for g in gradients(block, x, y, offset))


def test_frozen_and_thawed_parameters(root: Network) -> None:
    fit = Census.make(1, 'fit')
    before = root.blocks[0]
    for method in (Strategy.ROW, Strategy.THAW, Strategy.EXPERT):
        result = learn(root, fit, method, 42)
        after = result.candidate.blocks[0]
        assert result.initial_error == 0 and not any(p.flags.writeable for p in after.parameters)
        np.testing.assert_array_equal(before.w[:5], after.w[:5])
        np.testing.assert_array_equal(before.b, after.b)
        assert not after.w[6:].any()
        assert np.array_equal(before.v, after.v) == (method != Strategy.THAW)
        if method != Strategy.THAW:
            np.testing.assert_array_equal(root.logits(fit.x[:32]), result.candidate.logits(fit.x[:32]))
        if method == Strategy.EXPERT:
            assert after is before and result.candidate.blocks[-1].gate == 5
    for s in ('cal', 'test'):
        data = Census.make(1, s)
        with pytest.raises(ValueError):
            learn(root, data, Strategy.FULL, 41)
        with pytest.raises(ValueError):
            prune(Block(5, *before.parameters), data, root.logits(data.x))
    with pytest.raises(ValueError):
        judge(root, result, fit)


def test_permits_siblings_and_rollback(root: Network) -> None:
    host = Rehearsal(root)
    with pytest.raises(PermissionError):
        host.allow(Strategy.ROW, 42)
    a, b, c = [host.allow(Strategy.ROW, 42, approved=True) for _ in range(3)]
    assert a != b and not host.publish(a)
    with pytest.raises(PermissionError):
        host.prepare(replace(a, seed=99))
    with pytest.raises(PermissionError):
        Rehearsal(root).prepare(a)
    for p in (a, b, c):
        assert host.prepare(p).passed
    host.revoke(c)
    assert not host.publish(c) and host.stable is root
    with pytest.raises(PermissionError):
        host.prepare(a)
    assert host.publish(a) and not host.publish(b) and not host.publish(a)
    late = host.allow(Strategy.FULL, 42, approved=True)
    assert host.stable.lesson == 1
    host.rollback()
    assert host.stable is root and not host.publish(b)
    with pytest.raises(PermissionError):
        host.prepare(late)
    with pytest.raises(ValueError):
        host.rollback()


def test_failed_calibration_never_publishable(root: Network) -> None:
    host = Rehearsal(root)
    p = host.allow(Strategy.ROW, 42, approved=True)
    silent = Growth(Network(1, root.blocks), 0., 0, 0, 0)
    with patch('scripts.xdm_consolidation.learn', return_value=silent):
        assert not host.prepare(p).passed
    assert not host.publish(p) and host.stable is root


def test_reversal_certificate_and_negative_control(root: Network) -> None:
    assert reversal.bound(root) == (0, 0.)
    rng = np.random.default_rng(19)
    w = root.blocks[0].w.copy()
    for _ in range(100):
        w[5] = rng.normal(0, 5, 16)
        perturbed = Network(1, (replace(root.blocks[0], w=w),))
        assert reversal.read_margin(perturbed) <= 1e-12
    report = reversal.diagnostic()
    assert study.render(report) + '\n' == (study.ROOT / 'reversal.json').read_text()
    assert report['cal_rule'] == 896 and report['test_rule'] == 64
    for run in report['runs']:
        if run['strategy'] == 'row':
            assert not run['passed'] and run['margin'] <= run['row_bound'] < .1
            assert run['candidate']['correct_by_first_lesson'] == [32, 30]
        else:
            assert run['passed'] and run['candidate']['correct'] == 64


def test_campaign_reproduces_all_chains() -> None:
    report = study.benchmark()
    assert study.render(report) + '\n' == (study.ROOT / 'results.json').read_text()
    assert report['update_mac'] == 5734400 and len(report['runs']) == 45
    assert [r['cal_unordered_ceiling'] for r in report['census']] == [896, 1436, 2230]
    for row in report['runs']:
        assert row['published'] and row['stable_lesson'] == row['lesson']
        assert row['initial_error'] == 0 and row['candidate']['forgotten'] == 0
        assert row['candidate']['correct_by_first_lesson'] == [32, 32, 32, 48][:row['lesson'] + 1]
        assert row['candidate']['correct_reads'] == row['candidate']['read_targets']
        if row['strategy'] == 'pruned':
            assert row['prune_mac'] > 0 and row['units'] == [16, 12, 12, 14][:row['lesson'] + 1]
        if row['lesson'] == 3:
            assert row['stable']['correct'] == 144 and row['stable']['correct_reads'] == 20
    times = json.loads((study.ROOT / 'timing.json').read_text())
    assert len(times) == 45 and all(t['wall_ns'] > 0 and t['cpu_ns'] > 0 for t in times)


def test_exploration_does_not_bypass_failed_ancestor(root: Network) -> None:
    def reject_second(parent: Network, growth: Growth, cal: Census) -> Verdict:
        decision = judge(parent, growth, cal)
        return replace(decision, passed=False) if cal.lesson == 2 else decision

    with (patch.object(study, 'SEEDS', (42,)), patch.object(study, 'STRATEGIES', (Strategy.ROW,)),
          patch.object(study, 'rebuild', return_value=root), patch.object(study, 'judge', reject_second)):
        rows = study.benchmark()['runs']
    assert [r['passed'] for r in rows] == [True, False, True]
    assert [r['published'] for r in rows] == [True, False, False]
    assert [r['stable_lesson'] for r in rows] == [1, 1, 1]
    assert rows[-1]['candidate']['correct'] == 144 > rows[-1]['stable']['correct']
