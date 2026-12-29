"""C11 circuit gradients, explanatory boundaries, intervention and DAG integrity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts import xdm_question_loop
from scripts.benchmark_xdm_r4d3d3c11 import PIN, ROOT, evaluate, prepare
from scripts.xdm_branch_replay import State, experiments, populate, replay
from scripts.xdm_composition import (
    BANK, FEW, FINAL, FIT, HELD, INPUTS, NARROW, POOL, TREES, WIDE,
    forward, gradient, initial, learn, oracle,
)
from scripts.xdm_evidence import Role
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_question_control import PIN as QUESTION_PIN
from scripts.xdm_symptoms import compatible, execution_mismatch, question, signals, unanimous


def test_heldout_function_separation_and_bank() -> None:
    assert len(WIDE) == 341 and len(NARROW) == 268
    assert not set(FIT) & set(FINAL)
    assert len(HELD) == 75 and set(FEW).union(POOL) == set(FIT)
    for i, tree in enumerate(TREES):
        expected = [oracle(tree, x) for x in ALL]
        assert np.array_equal(BANK[:, i], expected)
        if tree in HELD:
            assert not (NARROW == expected).all(axis=1).any()


def test_gradient_and_circuit_isolation() -> None:
    z = np.vstack((initial(41, 1), initial(42, 1, True)))
    ids = np.array([FIT, FIT[::-1]])
    x = INPUTS[ids]
    y = np.array([[oracle(t, ALL[j]) for j in row] for t, row in zip(HELD[:2], ids, strict=True)])
    g = gradient(z, x, y)
    for index in np.ndindex(z.shape):
        old = z[index]
        z[index] = old + 1e-5
        high = ((forward(z, x)[0] - y)**2).sum()
        z[index] = old - 1e-5
        low = ((forward(z, x)[0] - y)**2).sum()
        z[index] = old
        assert (high - low) / (4e-5 * len(FIT)) == pytest.approx(g[index], abs=1e-9)
    assert np.allclose(learn(41, ids, y)[:1], learn(41, ids[:1], y[:1]), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        learn(41, np.zeros_like(ids), y)


def test_masked_witnesses_and_conflict() -> None:
    assert signals(WIDE, NARROW, 0, 1).deviation
    single = WIDE[1:2]
    for space in (single, WIDE, WIDE[:0]):
        for j in range(16):
            s = signals(space, space, j, 0)
            options = {int(row[i]) for row in space for i in (j, j ^ 8)}
            assert s.masked == (options.pop() if len(options) == 1 else -1)
            assert s.missing_matters == any(row[j] != row[j ^ 8] for row in space)
    assert signals(WIDE[:0], NARROW[:0], 0, 1).broad_empty
    assert not (unanimous(WIDE[:0]) >= 0).any()
    assert execution_mismatch('001', '011') == [1]
    assert execution_mismatch('001', '001') == []
    with pytest.raises(ValueError):
        compatible((FINAL[1],), np.array([1.]))


def test_active_selection_never_reads_final() -> None:
    for t in HELD:
        space = compatible(FEW, np.array([oracle(t, ALL[j]) for j in FEW]))
        q = question(space, True)
        assert q in POOL
        assert question(space[:1], True) is None
        yes = space[:, POOL].sum(axis=0)
        assert q == POOL[(yes * (len(space) - yes)).argmax()]


def test_duplicate_observation_cannot_count_as_new_evidence() -> None:
    with pytest.raises(ValueError):
        compatible((1, 1), np.array([1., 1.]))


def test_adam_serialized_continuation_and_empty_slice() -> None:
    start = State.fresh(initial(41, 1))
    examples = [Observation(ALL[1], True)]
    first = start.train(examples)
    recovered = State.unpack(first.pack())
    assert first.pack() == recovered.train([]).pack()
    assert first.train(examples).pack() == recovered.train(examples).pack()
    assert State.fresh(recovered.z).train(examples).pack() != recovered.train(examples).pack()
    assert not recovered.m.flags.writeable


def test_cache_identity_and_independent_descendants() -> None:
    book, _ = populate(0)
    orig = replay(book, 41, 'original')
    assert replay(book, 41, 'same', orig).steps == 0
    assert replay(book, 42, 'seed', orig).reused == ''
    altered = replace(orig.points['B'], data=orig.points['A'].data)
    changed = replace(orig, points={**orig.points, 'B': altered})
    assert replay(book, 41, 'changed', changed).reused == 'ACE'
    other, _ = populate(0)
    assert replay(other, 41, 'other', orig).reused == ''


def test_readded_input_invalidates_live_shorter_chain() -> None:
    book, victim = populate(0)
    full = replay(book, 41, 'full')
    old = book.get(victim.key, Role.TRAIN, at=book.now, known=book.now)
    assert old and isinstance(old.value, Observation)
    tomb = book.revoke(victim, observed=book.now + 1)
    short = replay(book, 41, 'short', full)
    assert short.points['A'].data == short.points['B'].data
    book.put(victim.key, old.value, observed=book.now + 1, start=0, previous=tomb)
    restored = replay(book, 41, 'restored', short)
    assert restored.reused == 'ACE'
    assert restored.points['F'].data == full.points['F'].data


def test_protocol_and_dag_report() -> None:
    assert hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() == PIN
    report = json.loads((ROOT / 'results.json').read_text())
    assert report['protocol'] == PIN
    dag = experiments()
    assert dag == report['traces']['dag']
    assert len(dag) == 30
    assert all(r['exact'] and not r['changes'] and r['reused'] == 'ACE' for r in dag)
    assert all(r['root_steps'] - r['partial_steps'] == 60 for r in dag)


def test_scores_and_interventions() -> None:
    report = json.loads((ROOT / 'results.json').read_text())
    for name, cases in (('full', FIT), ('few', FEW)):
        rows = report['traces'][name]
        for row in rows:
            row['tree'] = tuple(row['tree'])
        assert evaluate(rows, cases) == report['composition'][name]
    for name, scores in report['feedback'].items():
        assert xdm_question_loop.score(report['traces'][name]) == scores
        for plan, score in scores.items():
            base = scores['none:' + plan.split(':')[1]]
            assert score['covered'] + score['unknown'] == pytest.approx(1575)
            assert score['gained'] - score['lost'] == pytest.approx(
                score['covered'] - score['wrong'] - base['covered'] + base['wrong'])
        assert scores['noisy:raw']['wrong'] == scores['double_4/4:raw']['wrong']
        assert scores['decline:raw']['trained'] == 0


def test_single_seed_and_diagnostic() -> None:
    main = json.loads((ROOT / 'results.json').read_text())
    actual = prepare(41, FIT, {})
    assert json.loads(json.dumps(actual)) == main['traces']['full'][:75]
    diag = json.loads((ROOT / 'question.json').read_text())
    assert hashlib.sha256((ROOT / 'QUESTION.md').read_bytes()).hexdigest() == QUESTION_PIN == diag['protocol']
    for key, choice in (('active', 'active'), ('fixed', str(POOL[0]))):
        r = diag['scores'][choice]
        assert r['queries'] == 225
        assert r['wrong'] == main['feedback'][key]['perfect:raw']['wrong']
        assert r['released'] == main['feedback'][key]['perfect:guarded']['covered']
