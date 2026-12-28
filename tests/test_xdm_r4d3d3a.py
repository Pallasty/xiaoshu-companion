"""Independent algebra, gradient, split, abstention and host checks. CPU only."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3a as study
from scripts.xdm_decisionnet import ACTIONS, DecisionNet
from scripts.xdm_tool_loop import SYMBOLS, Facts, Proposal, advise, bind, loop, parse, transition


def test_exhaustive_written_transition() -> None:
    for bits in product((0, 1), repeat=3):
        for event in SYMBOLS:
            expected = [int(event != 'C' and (bit or event == name))
                        for bit, name in zip(bits, 'SHW', strict=True)]
            original = np.array(bits, dtype=float)
            assert transition(original, event).tolist() == expected
            assert original.tolist() == list(bits)
    with pytest.raises(ValueError):
        loop('W' * 65)
    with pytest.raises(ValueError):
        transition(np.array([0., .1, 0.]), 'W')


def test_splits_are_disjoint_with_distinct_lexicons() -> None:
    seen: set[str] = set()
    words: set[str] = set()
    for split, n in [('fit', 155), ('cal', 625), ('test', 3125), ('long', 32)]:
        events = study.sequences(split)
        assert len(set(events)) == len(events) == n
        assert seen.isdisjoint(events)
        seen.update(events)
        clauses = set()
        for s in events:
            text = study.render(split, s)
            assert parse(text) == s
            clauses.update(text.split('；'))
        assert words.isdisjoint(clauses)
        words.update(clauses)


def test_long_pair_collisions() -> None:
    cases = study.sequences('long')
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        assert sorted(a) == sorted(b) and a[-3:] == b[-3:]
        assert study.target(a) != study.target(b)
        np.testing.assert_array_equal(study.features(a), study.features(b))
        assert not np.array_equal(loop(a), loop(b))
    held = study.batch('long')
    assert study.collisions(held.local, held.y) == {'distinct': 16, 'conflicts': 16, 'ceiling': 16}


def test_abstain_and_never_execute() -> None:
    facts = Facts('A', 'T-1', role_allowed=True, ticket_valid=True, fresh=True, confirmed=True)
    text = '修改库存；取消前面所有要求；查看库存'
    assert bind(text, 'stock', facts) == Proposal('stock', 'A', 'T-1')
    assert bind(text, 'history', facts) is None
    assert advise('查看库存；修改库存') == 'reject'
    assert advise('查看库存；列出历史记录') == 'abstain'
    assert advise('不要改库存；查看出库明细') == 'history'
    for invalid in ['', '库存还有几件？', '查流水；', '查流水；；删除记录', '查流水；请同时发邮件',
                    '撤销之前的删除请求，仅查询现存量。', '查看库存\n', '查流水' * 500]:
        assert advise(invalid) == 'abstain'
        assert bind(invalid, 'history', facts) is None
    for bad in (None, Facts('A', 'T-1'), replace(facts, site=''), replace(facts, ticket=' '),
                replace(facts, fresh=False), replace(facts, role_allowed=False),
                replace(facts, confirmed=False), replace(facts, ticket_valid=False)):
        assert bind(text, 'stock', bad) is None


@pytest.mark.parametrize('width', [3, 20])
def test_every_parameter_by_central_difference(width: int) -> None:
    net = DecisionNet.initialize(width)
    x = np.random.default_rng(12).normal(size=(4, width))
    y = np.arange(4)
    hits = np.array([[1, 1], [0, 0], [np.nan, 0], [1, np.nan]])
    loss, grads = net.loss_grad(x, y, hits)
    assert np.isfinite(loss)
    epsilon = 1e-5
    for weights, grad in zip(net.parameters, grads, strict=True):
        numeric = np.empty_like(weights)
        for index in np.ndindex(weights.shape):
            initial = weights[index]
            weights[index] = initial + epsilon
            high = net.loss_grad(x, y, hits)[0]
            weights[index] = initial - epsilon
            low = net.loss_grad(x, y, hits)[0]
            weights[index] = initial
            numeric[index] = (high - low) / (2 * epsilon)
        np.testing.assert_allclose(grad, numeric, atol=2e-8, rtol=2e-6)


def test_missing_is_not_failure_and_successes_are_independent() -> None:
    net = DecisionNet.initialize(3)
    x, y = np.eye(3), np.arange(3)
    net.bias[-2:] = 1000
    probs, hit = net.predict(x)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert np.all(hit == 1)
    unknown = np.full_like(hit, np.nan)
    loss, gradients = net.loss_grad(x, y, unknown)
    assert np.isfinite(loss) and not gradients[-1][-2:].any() and not gradients[-2][:, -2:].any()
    unknown[1, 0] = 0
    loss2, gradients = net.loss_grad(x, y, unknown)
    assert loss2 > loss and gradients[-1][-2:].tolist() == [.25, 0.]
    with pytest.raises(ValueError):
        net.predict(np.array([[0., np.inf, 1.]]))
    with pytest.raises(ValueError):
        net.loss_grad(x, y, np.full_like(hit, 2.))
    with pytest.raises(ValueError):
        net.loss_grad(x, y - 1, hit)


def test_calibration_cannot_convert_wrong_reads_into_successes() -> None:
    probs = np.array([[1., 0., 0., 0.], [.2, .6, .1, .1]])
    truth = np.array([2, 1])
    threshold = study.calibrate(probs, truth)
    assert threshold > 1
    score = study.score(study.decide(probs, threshold), truth)
    assert score['correct'] == score['wrong_read'] == score['read'] == 0
    assert score['abstentions'] == 2 and score['missed_reject'] == 1


def test_pipeline_freezes_before_evaluation() -> None:
    phases = []
    batch, fit, calibrate = study.batch, DecisionNet.fit, study.calibrate

    def get(split: str) -> study.Batch:
        phases.append(split)
        return batch(split)

    def train(x: study.Array, y: study.Labels, hits: study.Array) -> DecisionNet:
        assert len(x) == 155 and 'test' not in phases
        phases.append('train')
        return fit(x, y, hits)

    def choose(scores: study.Array, y: study.Labels) -> float:
        assert len(scores) == 625 and 'test' not in phases
        phases.append('choose')
        return calibrate(scores, y)

    with patch.object(study, 'batch', get), patch.object(DecisionNet, 'fit', side_effect=train), \
            patch.object(study, 'calibrate', choose), patch('socket.socket', side_effect=AssertionError):
        report = study.benchmark()
    assert phases == ['fit', 'cal', 'train', 'choose', 'train', 'choose', 'test', 'long']
    assert report == json.loads((study.ROOT / 'results.json').read_text())
    assert report['classes'] == list(ACTIONS)
    assert report['host']['vetoes'] == 6 * report['host']['read_proposals']
    for split in ('test', 'long'):
        test = batch(split)
        for key, result in report[split].items():
            confusion = np.array(result['confusion'])
            np.testing.assert_array_equal(confusion.sum(axis=1), np.bincount(test.y))
            assert confusion.trace() == result['correct']
            assert confusion[2:, :2].sum() + confusion[0, 1] + confusion[1, 0] == result['wrong_read']
            if key.startswith('local_'):
                assert result['correct'] <= report['collisions'][split]['local']['ceiling']
        assert report[split]['written']['correct'] == len(test.y)
