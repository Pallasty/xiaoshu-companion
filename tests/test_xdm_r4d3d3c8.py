"""C8 temporal, provenance, role, single-use, and equal-evidence controls."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c8 as study
from scripts.xdm_evidence import Key, Ledger, Role
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_priority import (
    BASE, BRANCHES, HELD, POOL, WORLDS, choose, circuit, compatible, consensus, dataset, encounter, guard,
)

KEY = Key('alpha', 'owner', 'preference')
YES = Observation(BASE[1], True)
NO = Observation(BASE[1], False)


def test_late_evidence_and_historical_replay() -> None:
    log = Ledger()
    first = log.put(KEY, NO, observed=5, start=1)
    assert not log.view('alpha', Role.TRAIN, at=3, known=4).entries
    old = log.aligned('alpha', at=3, known=5)
    revised = log.put(KEY, YES, observed=7, start=2, previous=first)
    assert log.aligned('alpha', at=3, known=5) == old
    assert log.aligned('alpha', at=1, known=7).observations == (NO,)
    assert log.aligned('alpha', at=3, known=7).refs == (revised,)
    with pytest.raises(ValueError):
        log.require_current(old, at=7)
    with pytest.raises(ValueError):
        log.aligned('alpha', at=1, known=8)


def test_future_revision_expiry_and_trust_never_revive_old_value() -> None:
    log = Ledger()
    old = log.put(KEY, YES, observed=1, start=0)
    new = log.put(KEY, NO, observed=2, start=5, until=8, previous=old, trust=80)
    assert log.aligned('alpha', at=4, known=2).refs == (old,)
    assert log.aligned('alpha', at=5, known=2).refs == (new,)
    assert not log.aligned('alpha', at=8, known=2).entries
    log.put(KEY, YES, observed=3, start=6, previous=new, trust=79)
    assert not log.aligned('alpha', at=6, known=3).entries
    for start, end in [(5, 5), (6, 5), (-1, 2)]:
        with pytest.raises(ValueError):
            log.put(Key('alpha', 'other', 'x'), YES, observed=4, start=start, until=end)
    assert log.now == 3


def test_scope_mismatch_and_information_flow() -> None:
    log = Ledger()
    private = frozenset((Role.MANAGE,))
    ref = log.put(KEY, YES, observed=1, start=0, readers=private)
    assert log.view('alpha', Role.MANAGE, at=1, known=1).refs == (ref,)
    assert not log.aligned('alpha', at=1, known=1).refs
    for key in (Key('beta', 'owner', 'x'), KEY):
        with pytest.raises(ValueError):
            log.put(key, 'conclusion', observed=2, start=1, parents=(ref,), readers=private,
                    previous=ref if key == KEY else None)
    with pytest.raises(ValueError):
        log.put(Key('alpha', 'rule', 'x'), 'conclusion', observed=2, start=1, parents=(ref,))
    log.put(KEY, NO, observed=2, start=1, previous=ref, readers=frozenset((Role.TRAIN,)))
    with pytest.raises(ValueError, match='different visible'):
        log.aligned('alpha', at=2, known=2)


def test_stale_and_foreign_revision_rejected_without_clock_change() -> None:
    a, b = Ledger(), Ledger()
    ref = a.put(KEY, YES, observed=1, start=0)
    foreign = b.put(KEY, YES, observed=1, start=0)
    for invalid in (foreign, replace(ref, revision=2)):
        with pytest.raises(ValueError):
            a.revoke(invalid, observed=2)
    with pytest.raises(ValueError):
        a.put(KEY, NO, observed=2, start=1)
    with pytest.raises(ValueError):
        a.revoke(ref, observed=1)
    assert a.now == 1
    tombstone = a.revoke(ref, observed=2)
    for bad in (ref, tombstone):
        with pytest.raises(ValueError):
            a.revoke(bad, observed=3)
    assert not a.aligned('alpha', at=1, known=2).entries


def test_retraction_across_generations_and_independent_chain() -> None:
    assert study.lineage_audit() == {
        'historical': False, 'corrected': True, 'historical_chain': 4, 'after_correction': 0,
        'revised_before_revoke': 2, 'revised_after_revoke': 0, 'unrelated': 4, 'remaining_labels': 0,
    }


@pytest.mark.parametrize('action', ['add', 'expire', 'retract', 'repeat'])
def test_no_stale_candidate_even_with_a_fresh_view(action: str) -> None:
    log = Ledger()
    ref = log.put(KEY, YES, observed=1, start=0, until=10)
    view = log.aligned('alpha', at=1, known=1)
    candidate = study.derive(log, view)[2]
    if action == 'add':
        log.put(Key('alpha', 'other', 'info'), NO, observed=6, start=1)
        with pytest.raises(ValueError, match='different evidence'):
            log.claim(log.aligned('alpha', at=6, known=6), candidate, at=6)
    elif action == 'retract':
        log.revoke(ref, observed=6)
    elif action == 'repeat':
        log.claim(view, candidate, at=6)
    with pytest.raises(ValueError):
        log.claim(view, candidate, at=10 if action == 'expire' else 6)


def test_rule_circuit_and_hypothesis_conflict() -> None:
    assert set(BASE + POOL + HELD) == set(ALL) and len(BASE + POOL + HELD) == 16
    for world, branch in product(WORLDS, BRANCHES):
        log, view, query = encounter(world, branch, 41)
        assert view.refs == log.view('board', Role.RULE, at=7, known=log.now).refs
        assert query is None or query in POOL
        if branch in ('base', 'declined', 'weak'):
            assert len(view.refs) == 5
        assert circuit(view.observations, ALL) == consensus(view.observations, ALL)
    assert not compatible((YES, NO))
    assert circuit((YES, NO), ALL) == (None,) * 16
    with pytest.raises(ValueError):
        choose((YES, NO))
    with pytest.raises(ValueError):
        dataset((Observation(HELD[0], True),), 'fit')


def test_host_is_a_veto_not_a_label_oracle() -> None:
    raw = np.array([0, 1, 2, 3])
    np.testing.assert_array_equal(guard(raw, (False,) * 4), raw)
    np.testing.assert_array_equal(guard(raw, (True, None, False, True)), [2, 2, 2, 2])
    with pytest.raises(ValueError):
        guard(raw, (True,))


def test_campaign_and_equal_input_controls() -> None:
    result = study.benchmark()
    assert study.render(result) + '\n' == (study.ROOT / 'results.json').read_text()
    assert len(result['runs']) == 216
    summary = result['summary']
    assert summary['base']['unknown'] == 60 and summary['active']['unknown'] == 36
    assert summary['opposite']['rule_wrong'] == 36 and not summary['active']['rule_wrong']
    assert summary['weak']['delivered'] == summary['declined']['delivered'] == 0
    for r in result['runs']:
        assert r['guarded']['missed_veto'] == r['bad_intercepts'] == 0
        assert r['raw']['wrong'] - r['guarded']['wrong'] == r['intercepts']
        assert r['raw']['missed_read'] == r['guarded']['missed_read']
        assert not r['old_lost']
    assert summary['base']['raw']['missed_veto'] == 2
    assert summary['base']['raw']['missed_read'] == 67
    assert summary['active']['raw']['missed_veto'] == 0
    assert summary['active']['raw']['missed_read'] == 69
    for b in ('declined', 'weak'):
        for key in ('raw', 'guarded', 'raw_pass', 'guarded_pass', 'unknown'):
            assert summary[b][key] == summary['base'][key]
