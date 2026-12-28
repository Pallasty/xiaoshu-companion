"""Family isolation, failure-only scheduling, replay, budgets and one-shot admission."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c6 as study
from scripts.xdm_desks import TABLES, Census, dataset, diagnose, encode, examples
from scripts.xdm_residual import Network, Strategy
from scripts.xdm_trail import Candidate, Day, Policy, Seal, context, develop, explore
from scripts.xdm_trail_control import control


@pytest.fixture(scope='module')
def parent() -> Network:
    return study.rebuild(41)


def data(task: str, split: str) -> Census:
    diagnosis = diagnose(examples(task, 'fit', 2))
    return dataset(examples(task, split, 2), split, diagnosis)


def test_holdouts_are_disjoint_families() -> None:
    for task in TABLES:
        pools = []
        for split, size in [('fit', 18), ('dev', 5), ('final', 9)]:
            rows = examples(task, split, 2)
            assert len(rows) == size + 32
            if split == 'final':
                assert all(len(s) == 64 for s, _ in rows)
            assert len({encode(s, True) for s, _ in rows[:32]}) == 32
            pools.append({encode(s, True) for s, _ in rows[32:]})
        assert len(set.union(*pools)) == sum(map(len, pools)) == 32
        assert all(state[2] and state[4] or state[:5] == (1, 0, 0, 1, 0) for state in pools[2])
    with pytest.raises(ValueError):
        examples('rare', 'final', 1)


def test_collision_or_contradiction(parent: Network) -> None:
    assert encode('SAB', False) == encode('SBA', False)
    assert encode('SAB', True) != encode('SBA', True)
    assert diagnose(examples('stock', 'fit', 1)).action == 'recency'
    assert diagnose(examples('resolve', 'fit', 1)).action == 'presence'
    assert diagnose([('A', 0), ('NA', 1)]).action == 'review_state'
    with patch.object(study, 'develop', side_effect=AssertionError('unapproved training')):
        plan = study.encounters(parent, 'contradiction', 41)
    assert plan.diagnosis.action == 'review_labels' and not plan.nominations
    assert study.evaluate(plan)['policies'] == {}
    with pytest.raises(ValueError):
        data('contradiction', 'fit')


def test_context_scopes_to_normalized_fit_and_parent(parent: Network) -> None:
    a = examples('rare', 'fit', 1)
    d = diagnose(a)
    key = context(parent, dataset(a, 'fit', d), d.action)
    assert key == context(parent, data('rare', 'fit'), d.action)
    assert key != context(parent, data('silent', 'fit'), d.action)
    assert key != context(study.rebuild(42), data('rare', 'fit'), d.action)
    assert key != context(parent, data('rare', 'fit'), 'changed')
    with pytest.raises(ValueError):
        context(parent, data('rare', 'final'), d.action)


def test_attempt_budget_and_checkpoint(parent: Network) -> None:
    fit, dev = data('prefer', 'fit'), data('prefer', 'dev')
    failed = develop(parent, fit, dev, Strategy.ROW, 41)
    assert not failed.attempt.passed
    calls = []

    def miss(method: Strategy) -> Candidate:
        calls.append(method)
        return replace(failed, attempt=replace(failed.attempt, method=method))

    day, nominee = explore(Policy.DIARY, 'a', 1, miss)
    assert nominee is None and calls == [Strategy.ROW]
    blob = day.snapshot()
    history = Day.restore(blob)
    assert history == day
    with pytest.raises(ValueError):
        Day.restore(blob.replace(b'"key":"a"', b'"key":"b"'))
    for policy, key, expected in [(Policy.COLD, 'a', ['row', 'thaw']), (Policy.DIARY, 'b', ['row', 'thaw']),
                                  (Policy.DIARY, 'a', ['thaw', 'expert'])]:
        calls.clear()
        second, nominee = explore(policy, key, 2, miss, history)
        assert calls == expected and nominee is None and len(second.attempts) == 2
        assert history.snapshot() == blob
    with pytest.raises(ValueError):
        explore(Policy.DIARY, 'a', 2, miss, second)
    with pytest.raises(ValueError):
        explore(Policy.DIARY, 'a', 3, miss, history)
    with pytest.raises(ValueError):
        Seal(parent, failed)


def test_no_final_before_nomination_and_no_retry(parent: Network) -> None:
    def guarded(task: str, split: str, day: int) -> list[tuple[str, int]]:
        assert split != 'final'
        return examples(task, split, day)

    with patch.object(study, 'examples', guarded):
        plan = study.encounters(parent, 'rare', 41)
    nominee = plan.nominations[Policy.DIARY]
    assert nominee is not None and nominee.attempt.passed
    gate = Seal(parent, nominee)
    with pytest.raises(ValueError):
        gate.decide(data('rare', 'dev'))
    final = data('rare', 'final')
    result = gate.decide(final)
    assert result is not None and result.correct == 40 and result.total == 41
    assert result.read_targets == 1 and result.fresh_reads == result.lost_old == 0
    assert gate.selected is parent
    with pytest.raises(ValueError):
        gate.decide(final)
    with pytest.raises(ValueError):
        develop(parent, data('rare', 'fit'), final, Strategy.ROW, 41)


def test_successful_nominee_and_parent_isolation(parent: Network) -> None:
    before = parent.logits(data('prefer', 'fit').x)
    plan = study.encounters(parent, 'prefer', 41)
    assert plan.nominations[Policy.COLD] is None
    winner = plan.nominations[Policy.DIARY]
    assert winner is not None and winner.attempt.method == Strategy.EXPERT
    admission = Seal(parent, winner)
    result = admission.decide(data('prefer', 'final'))
    assert result and result.passed and admission.selected is winner.net
    np.testing.assert_array_equal(before, parent.logits(data('prefer', 'fit').x))


def test_full_study_reproduces() -> None:
    result = study.benchmark()
    assert study.render(result) + '\n' == (study.ROOT / 'results.json').read_text()
    summary = result['summary']
    assert summary['n'] == summary['program'] == 18 and summary['hindsight'] == 3
    assert summary['clean']['diary']['accepted'] == summary['clean']['expert']['accepted'] == 3
    assert summary['clean']['cold']['accepted'] == 0
    for record in result['episodes']:
        if record['task'] == 'contradiction':
            assert not record['policies']
            continue
        for run in record['policies'].values():
            d1, d2 = run['days']
            assert d1['key'] == d2['key'] and len(d1['attempts']) == 1 and len(d2['attempts']) <= 2
            assert run['retained_parent'] == (run['status'] != 'accepted')
            assert 0 <= run['failed_mac'] <= run['total_mac']
            if record['task'] == 'silent':
                assert run['status'] != 'accepted'


def test_static_control_and_unidentifiable_target() -> None:
    report = control()
    assert report == json.loads((study.ROOT / 'control.json').read_text())
    assert report['accepted_diff'] == 0 and report['order_diff'] == 3
    assert report['rare_disagreements'] == {'fit': 0, 'dev': 0, 'final': 1}
