"""Independent controls for the C1 exploratory sandbox. No model service required."""

from __future__ import annotations

import json
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c1 as study
from scripts.benchmark_xdm_r4d3d3b2 import audit
from scripts.xdm_decisionnet import Array, DecisionNet, Labels
from scripts.xdm_loop_search import BANK, propose, states
from scripts.xdm_pair_explorer import FitPool, validate


def test_all_pair_bounds_match_full_replay() -> None:
    streams = ['SHNU', 'SHUN', 'HSNU', 'HSUN']
    y = np.array([1, 0, 0, 1])
    pool = FitPool(streams, y)
    assert pool.base == pool.single == 2 and not propose(streams, y)
    perfect = 0
    for i, j in combinations(range(len(BANK)), 2):
        x = states(streams, (BANK[i], BANK[j]))
        np.testing.assert_array_equal(x, np.column_stack([pool.core, pool.columns[i], pool.columns[j]]))
        # Independent majority count: group by literal rows rather than the cached scorer.
        groups = {tuple(row) for row in x}
        correct = sum(np.bincount(y[(x == row).all(axis=1)]).max() for row in groups)
        assert pool.bound((i, j)) == correct
        perfect += int(correct == len(y))
    assert perfect == 4
    assert len(pool.shortlist(diverse=True)) == 2
    assert pool.propose().evaluations == pool.propose().perfect == 1


def test_no_spurious_growth_for_constant_or_redundant_signals() -> None:
    one = FitPool(['S', 'SS'], np.array([0, 1]))
    assert not one.propose().layout and not one.propose().evaluations
    two = FitPool(['SHNU', 'SHUN', 'HSNU', 'HSUN'], np.array([0, 0, 1, 1]))
    assert two.single == 4 and not two.propose().layout
    with pytest.raises(ValueError):
        two.compare([(0, 0)])
    with pytest.raises(ValueError):
        FitPool(['S'], np.array([-1]))


def test_tasks_are_balanced_and_splits_disjoint() -> None:
    assert len(set(study.settings())) == 15
    for key in study.settings():
        fit, cal = study.partitions(key)
        test = study.stress()
        assert len(set(fit + cal + test)) == 600
        assert {len(s) for s in test} == {8, 16, 32, 64}
        for rows, n in [(fit, 20), (cal, 100), (test, 480)]:
            # Scan first-to-last, replacing each pair's winner on every appearance.
            reference = []
            for s in rows:
                for c in s:
                    if c in key[:2]:
                        left = c == key[1]
                    if c in key[2:]:
                        right = c == key[3]
                reference.append(int(left == right))
            assert len(rows) == n and sum(reference) == n // 2
            assert study.relation(key, rows).tolist() == reference


def test_perfect_fit_shortcut_is_not_promoted() -> None:
    fit, cal = study.partitions('SHNU', shortcut=True)
    y, truth = study.relation('SHNU', fit), study.relation('SHNU', cal)
    pair = FitPool(fit, y).propose()
    result = validate(fit, y, pair.layout, cal, truth)
    assert pair.ceiling == len(y) and result.candidate is not None
    assert np.array_equal(result.candidate.predict(fit), y)
    assert result.candidate_correct == 68 and result.baseline_correct == 50
    assert result.selected is result.baseline
    with pytest.raises(ValueError, match='overlaps'):
        validate(fit, y, pair.layout, fit, y)
    no_change = validate(fit, y, (), cal, truth)
    assert no_change.candidate is None and no_change.selected is no_change.baseline


def test_held_out_labels_do_not_train_or_reselect() -> None:
    phases = []
    train, propose_pair, stress = DecisionNet.fit, FitPool.propose, study.stress

    def fit(x: Array, y: Labels, hits: Array) -> DecisionNet:
        phases.append('train')
        assert len(y) == len(x) == 20 and np.isnan(hits).all()
        return train(x, y, hits)

    def choose(pool: FitPool, *, diverse: bool = True) -> study.Proposal:
        assert len(pool.y) == 20
        phases.append('choose' if diverse else 'control')
        return propose_pair(pool, diverse=diverse)

    def test_data() -> list[str]:
        phases.append('test')
        return stress()

    with patch.object(DecisionNet, 'fit', side_effect=fit), patch.object(FitPool, 'propose', choose), \
            patch.object(study, 'stress', test_data):
        row = study.trial('SHNU')
    assert phases == ['choose', 'control', 'train', 'train', 'test']
    assert row['accepted'] and row['retained_test'] == 480


def test_protocol_and_report_are_reproducible() -> None:
    with patch('socket.socket', side_effect=AssertionError):
        report = study.benchmark()
    assert report == json.loads((study.ROOT / 'results.json').read_text())
    a = report['rewire']
    assert a['methods']['strict']['retained'] == [0, 0, 0]
    assert a['methods']['one_round_grace']['budget_used'] == 18
    for name in ('one_round_grace', 'exhaustive'):
        col = tuple(a['methods'][name]['retained'])
        evidence = audit(col)
        assert evidence['first_action_error'] is None and 'facts' in evidence['conflicts']
    data = {tuple(row['column']): row for row in a['columns']}
    winners = []
    for row in a['post_hoc']:
        assert row['budget_used'] == 10
        first = data[tuple(row['first'])]
        assert not first['admit']
        if row['best'] == [1, 1, 0]:
            winners.append(first)
    assert len(winners) == 2 and all(r['fit'] < data[study.ZERO]['fit'] for r in winners)
    for row in report['orders']:
        fit = row['fit']
        assert not row['old_proposed'] and fit['single'] == fit['base'] == 10
        assert fit['balance_budget'] == fit['diverse_budget'] == 6
        assert fit['exhaustive_perfect'] == 4 and fit['exhaustive_pairs'] == 630
        assert fit['balance'] == fit['diverse'] == row['trial_fit'] == 20
        assert row['trial_cal'] == 100 and row['retained_test'] == 480
