"""C2 controls: distinct remote histories, intervention isolation and reference lifetime."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c2 as study
from scripts.xdm_binding import Fact, Key, Ledger
from scripts.xdm_decisionnet import Array, DecisionNet, Labels
from scripts.xdm_fit_intervention import rank_probes, select_probes
from scripts.xdm_loop_search import BANK, states
from scripts.xdm_pair_explorer import FitPool


def test_same_suffix_opposite_answers_and_no_target_repetition() -> None:
    arms, _ = study.training_arms()
    cal = {s + 'CC' for s in study.partitions(study.KEY)[1]}
    test = study.challenge()
    assert len(set(test)) == len(test) == 1920 and len(cal) == 100
    assert set(arms['all']).isdisjoint(cal | set(test)) and cal.isdisjoint(test)
    groups = defaultdict(Counter)
    gold = study.relation(study.KEY, test)
    for seq, answer in zip(test, gold, strict=True):
        assert len(seq) <= 64 and not set(seq[5:]).intersection('SHNU')
        assert sorted(seq[:5]) == sorted('SHWNU')
        assert answer == (('S' in seq[:seq.index('H')]) == ('N' in seq[:seq.index('U')]))
        groups[seq[5:]][int(answer)] += 1
    assert len(groups) == 16 and all(dict(g) == {0: 60, 1: 60} for g in groups.values())
    assert not states(test).any()
    perfect = study.order_scores(test, gold, gold)
    assert perfect['pairs'] == {'SH': 960, 'NU': 960} and perfect['all_five_positions'] == 384
    assert study.order_scores(test, gold, np.zeros_like(gold))['pairs'] == {'SH': 0, 'NU': 0}


def test_selection_uses_only_seed_labels_and_unlabeled_responses() -> None:
    calls = []
    original = study.relation

    def label(key: str, rows: list[str]) -> Labels:
        calls.append(rows)
        return original(key, rows)

    with patch.object(study, 'relation', label):
        arms, evidence = study.training_arms()
    assert calls == [arms['seed']]
    assert len(arms['seed']) == 4 and len(arms['all']) == 20
    assert set(arms['intervene']) & set(arms['placebo']) == set(arms['seed'])
    assert set(arms['intervene'] + arms['placebo']) <= set(arms['all'])
    assert set(evidence['placebo'].values()) == {0} and set(evidence['intervene'].values()) == {4}
    for name in ('intervene', 'placebo'):
        assert len(arms[name]) == 8
        assert Counter(s.replace('W', '') for s in arms[name]) == {
            'SHNUC': 2, 'SHUNC': 2, 'HSNUC': 2, 'HSUNC': 2}
    seed = arms['seed']
    pool = FitPool(seed, original(study.KEY, seed))
    layout = pool.propose().layout
    unseen = sorted(set(arms['all']) - set(seed), reverse=True)
    probes = rank_probes(pool, layout, unseen)
    assert [p.stream for p in select_probes(probes, 'W', maximize=True)] == arms['intervene'][4:]
    # Check disagreement via literal per-row partitions, without the alignment implementation.
    for probe in probes:
        count = 0
        for bit in layout:
            votes = Counter()
            anchor = pool.columns[BANK.index(bit)]
            for i, col in enumerate(pool.columns):
                if np.array_equal(col == col[0], anchor == anchor[0]):
                    votes[bool(states([probe.stream], (BANK[i],))[0, -1] == col[0])] += 1
            count += votes[True] * votes[False]
        assert probe.disagreement == count
    with pytest.raises(ValueError):
        rank_probes(pool, layout, unseen * 2)
    with pytest.raises(ValueError):
        select_probes(probes, 'Z', maximize=False)


def test_reuse_same_key_and_same_version_never_revives_old_handle() -> None:
    ledger = Ledger(1)
    key = Key('A', 'milk', 'request')
    expired = []
    for generation in range(1, 10):
        tick = generation * 3
        first = ledger.create(key, 1, tick)
        assert first and first.slot == 0 and first.generation == generation and first.version == 1
        before = ledger.snapshot()
        for ref in expired:
            assert ledger.read(ref) is None
            assert ledger.revise(ref, 'A', 3, 1000) is None and not ledger.cancel(ref, 'A', 1000)
        assert ledger.snapshot() == before
        next_ref = ledger.revise(first, 'A', 2, tick + 1)
        assert next_ref == replace(first, version=2)
        assert ledger.read(first) is None and ledger.read(next_ref) == Fact(next_ref, tick, tick + 1, 2)
        assert ledger.cancel(next_ref, 'A', tick + 2)
        expired.extend((first, next_ref))


def test_wrong_actor_cross_instance_capacity_and_receipt_are_guarded() -> None:
    a, b = Ledger(), Ledger()
    req = Key('A', 'milk', 'request')
    other = Key('B', 'milk', 'receipt')
    first, foreign = a.create(req, 1, 1), b.create(req, 1, 1)
    assert first and foreign and first != foreign
    assert a.create(req, 1, 2) is None
    receipt = a.create(other, 3, 2)
    assert receipt
    old = a.snapshot()
    assert a.create(Key('A', 'bread', 'request'), 1, 100) is None
    for invalid in [foreign, replace(first, key=other), replace(first, slot=2), replace(first, version=2)]:
        assert a.read(invalid) is None and not a.cancel(invalid, 'A', 100)
    assert not a.cancel(first, 'B', 100) and a.revise(first, 'B', 3, 100) is None
    assert not a.cancel(receipt, 'B', 100) and a.revise(receipt, 'B', 3, 100) is None
    assert a.revise(first, 'A', 0, 100) is None and not a.cancel(first, 'A', 2)
    assert a.snapshot() == old
    assert a.cancel(first, 'A', 3) and a.read(receipt) == old[1]
    with pytest.raises(ValueError):
        replace(first, slot=-1)
    with pytest.raises(ValueError):
        replace(first, generation=True)
    with pytest.raises(ValueError):
        Ledger(0)
    with pytest.raises(ValueError):
        Key(' ', 'milk', 'request')


def test_binding_controls_distinguish_generation_version_and_payload() -> None:
    report = study.bindings()
    assert report['counts'] == {'scenarios': 48, 'denied': 288, 'receipt_preserved': 48,
                                'queries': 528, 'live': 288, 'stale': 240}
    methods = report['methods']
    assert methods['exact'] == methods['dictionary'] == {
        'correct_role': 528, 'correct_fact': 528, 'stale_return': 0, 'live_miss': 0}
    assert [methods[k]['stale_return'] for k in ('slot', 'key', 'generation', 'version_only')] == [144, 80, 48, 16]
    assert methods['stale_payload']['correct_role'] == 528 and methods['stale_payload']['correct_fact'] == 480


def test_freeze_before_challenge_and_reproduce() -> None:
    phases = []
    train, challenge = DecisionNet.fit, study.challenge

    def fit(x: Array, y: Labels, hits: Array) -> DecisionNet:
        assert len(x) in (4, 8, 20) and np.isnan(hits).all() and 'test' not in phases
        phases.append('fit')
        return train(x, y, hits)

    def test_data() -> list[str]:
        phases.append('test')
        return challenge()

    with patch.object(DecisionNet, 'fit', side_effect=fit), patch.object(study, 'challenge', test_data), \
            patch('socket.socket', side_effect=AssertionError):
        result = study.benchmark()
    assert phases == ['fit'] * 8 + ['test']
    assert result == json.loads((study.ROOT / 'results.json').read_text())
    recall = result['recall']
    assert set(recall['ceilings'].values()) == {960}
    for name in ('seed', 'placebo'):
        arm = recall['arms'][name]
        assert arm['candidate_cal'] == 68 and not arm['accepted']
        assert arm['candidate']['correct'] == 1040 and arm['retained']['correct'] == 960
    for name in ('all', 'intervene'):
        arm = recall['arms'][name]
        assert arm['accepted'] and arm['rows'] == [['S', 'H'], ['N', 'U']]
        assert arm['retained']['pairs'] == {'SH': 960, 'NU': 960}
        for key in ('direct', 'dictionary', 'joint_ridge'):
            assert arm['retained'] == recall['controls'][key]
    assert recall['controls']['concat_ridge']['correct'] == 960
