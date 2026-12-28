"""Offline regression tests: growth, retention, destructive aliasing and text errors."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3b as study
from scripts.xdm_decisionnet import ACTIONS, DecisionNet
from scripts.xdm_loop_search import BANK, EVENTS, Bit, Model, acceptable, propose, search, states
from scripts.xdm_tool_loop import WEIGHTS, loop


def test_basis_and_every_extended_transition() -> None:
    assert len(BANK) == len({tuple(b.row()) for b in BANK}) == 36
    assert not WEIGHTS.flags.writeable
    layout = (Bit('U', 'C'),)
    assert layout[0].row() == [0, 0, 0, -1, 0, 1]
    for bits in product((0, 1), repeat=4):
        prefix = 'N' + ''.join(s for s, on in zip('SHWU', bits, strict=True) if on)
        cases = [prefix + event for event in EVENTS]
        expected = [[int(c != 'C' and (s == c or on)) for s, on in zip('SHWU', bits, strict=True)]
                    for c in EVENTS]
        np.testing.assert_array_equal(states(cases, layout), expected)
        for seq in cases:
            np.testing.assert_array_equal(states([seq])[0], loop(seq.replace('U', 'N')))
            assert study.target(seq) == study.written(seq)


def test_budget_and_invalid_streams() -> None:
    for rows in ([], [''], ['S?W'], ['N' * 65]):
        with pytest.raises(ValueError):
            states(rows)
    for layout in (BANK[:3], (BANK[0], BANK[0]), (Bit('U', 'U'),), (Bit('XX'),)):
        with pytest.raises(ValueError):
            states(['SH'], layout)
    np.testing.assert_array_equal(states(['U', 'UC', 'CU', 'U' + 'N' * 63], (Bit('U', 'C'),))[:, 3],
                                  [1, 0, 1, 1])


def test_growth_uses_fit_conflicts_not_always_the_same_bit() -> None:
    fit = study.sequences(1, 2, 3)
    assert propose(fit, study.labels(fit)) == (Bit('U', 'C'), Bit('U'))
    assert propose(fit, study.labels(study.alias(fit))) == ()
    swapped = [s.translate(str.maketrans('UN', 'NU')) for s in fit]
    assert propose(swapped, study.labels(fit))[0] == Bit('N', 'C')


def test_gate_protects_individual_successes_and_read_boundaries() -> None:
    truth = np.array([0, 1, 2, 3, 0, 1])
    mask = np.array([True, False, False, False, False, False])
    old = np.array([0, 3, 3, 0, 3, 3])
    assert acceptable(old, truth, truth, mask)
    assert not acceptable(truth, truth, truth, mask)
    for i, error in [(0, 3), (2, 3), (3, 0)]:
        candidate = truth.copy()
        candidate[i] = error
        assert not acceptable(old, candidate, truth, mask)
    assert not acceptable(old, np.array([0, 3, 2, 3, 0, 1]), truth, ~mask)
    # Losing even a non-legacy, previously correct answer vetoes a net gain.
    assert not acceptable(old, np.array([3, 1, 2, 3, 0, 1]), truth, ~mask)
    previous = np.zeros(101, dtype=int)
    previous[0] = 1
    assert not acceptable(previous, np.zeros_like(previous), np.zeros_like(previous), previous == 0)


def test_corrupted_observation_rolls_back_exact_network() -> None:
    fit, cal = study.sequences(1, 2, 3), study.sequences(4)
    run = search(study.alias(fit), study.labels(fit), study.alias(cal), study.labels(cal),
                 legacy=np.array(['U' not in s for s in cal]))
    assert run.selected is run.baseline
    before, after = run.trace
    assert after['cal_correct'] > before['cal_correct'] and after['wrong_read'] == 0
    assert after['forgotten'] == 64 and after['legacy_errors'] == 60
    assert after['decision'] == 'rollback'


def test_text_split_and_unknown_clause_veto() -> None:
    seen = set()
    for name, count in [('fit', 60), ('cal', 12), ('test', 24)]:
        rows = study.load(name)
        assert len(rows) == len({tuple(words) for _, words in rows}) == count
        words = {t for _, clauses in rows for t in clauses}
        assert seen.isdisjoint(words)
        seen.update(words)
        if name == 'fit':
            assert Counter(seq for seq, _ in rows) == {s: 10 for s in EVENTS}
            encoder = study.Encoder(rows)
            assert encoder.encode('xyz', 0.) == study.keyword('xyz') == '?'
    model = Model((), DecisionNet.initialize(3))
    with patch.object(Model, 'predict', side_effect=AssertionError):
        result = study.evaluate([('SW', ['a', 'b'])], ['S?'], model)
        assert result['fallback'] == 1 and result['read'] == 0 and result['missed_reject'] == 1


def test_frozen_pipeline_without_network_or_test_training() -> None:
    train, load, sequences = DecisionNet.fit, study.load, study.sequences
    seen = []

    def fit(x: study.Array, y: study.Labels, hits: study.Array) -> DecisionNet:
        assert x.shape[0] in (155, 258) and not seen
        return train(x, y, hits)

    def get(*sizes: int, alphabet: str = EVENTS) -> list[str]:
        if 5 in sizes:
            seen.append('frozen')
        return sequences(*sizes, alphabet=alphabet)

    def partition(split: str) -> study.Dialogues:
        seen.append(split)
        return load(split)

    with patch.object(DecisionNet, 'fit', side_effect=fit), patch.object(study, 'sequences', get), \
            patch.object(study, 'load', partition), patch('socket.socket', side_effect=AssertionError):
        report = study.benchmark()
    assert seen == ['frozen', 'frozen', 'fit', 'cal', 'test']
    assert report == json.loads((study.ROOT / 'results.json').read_text())
    assert report['legacy_search'][0]['decision'] == 'no_ceiling_gain'
    assert [t['parameters'] for t in report['search']] == [166, 198, 182, 182]
    assert report['selected_rows'] == [[0, 0, 0, -1, 0, 1]]
    for name, n in [('test', 7776), ('long', 64), ('legacy', 3125)]:
        metrics = report[name]
        assert metrics['selected'] == metrics['written']
        assert metrics['selected']['correct'] == n
        assert metrics['aliased']['correct'] <= metrics['aliased_stream_bound']
        assert metrics['base']['correct'] == metrics['base_bound']['ceiling']
    text = report['chinese']
    assert text['action_order'] == list(ACTIONS)
    assert text['oracle']['correct'] == 24
    assert text['cal_ridge']['wrong_read'] == 0
    assert text['ridge']['wrong_read'] == text['ridge']['missed_reject'] == 1
    assert text['ridge']['observed'][17] == 'NS' and text['ridge']['observed'][19] == 'UU'
