"""C10 deterministic offline routing and replay checks."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from scripts.benchmark_xdm_r4d3d3c10 import ROOT, benchmark, render
from scripts.xdm_evidence import Role
from scripts.xdm_prefix import ROWS, SUBJECT, key, nearest, populate, replay
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_prior_control import diagnostic
from scripts.xdm_relations import FIT, table
from scripts.xdm_review import mass, review
from scripts.xdm_routing import (
    POOLS, TASKS, consensus, dense_gradient, design, gate_gradient, hypotheses,
    initial, labels, routed, selected, softmax, train_gate, truth,
)


def test_independent_oracle_and_sparse_bank() -> None:
    bank = table('relations', 1)
    for row, x in enumerate(ALL):
        for i in range(30):
            assert selected(i, x) == bank[row, i] == truth(i, x)
    weights = np.zeros((2, 30))
    weights[1, 29] = 1
    pred, routes = routed(weights, ALL, 1)
    assert routes == [[0], [29]]
    assert np.array_equal(pred, np.r_[bank[:, 0], bank[:, 29]])
    with pytest.raises(ValueError):
        routed(weights, ALL, 0)


def test_gate_gradients_and_task_isolation() -> None:
    z = np.stack([initial(41), initial(42)])
    context, _, bank = design(FIT)
    y = labels(FIT)[:2]
    g = gate_gradient(z, context, bank, y)

    def loss() -> float:
        pred = ((context @ softmax(z)) * bank).sum(axis=-1)
        return float(np.square(pred - y).sum() / (2 * len(bank)))

    for idx in np.ndindex(z.shape):
        old = z[idx]
        z[idx] = old + 1e-5
        high = loss()
        z[idx] = old - 1e-5
        low = loss()
        z[idx] = old
        assert (high - low) / 2e-5 == pytest.approx(g[idx], abs=1e-9)
    before = z.copy()
    joint = train_gate(z, context, bank, y, 20)
    assert np.array_equal(z, before)
    assert np.array_equal(joint[0], train_gate(z[0], context, bank, y[0], 20))
    with pytest.raises(ValueError):
        train_gate(z, context, bank, y + 2, 1)


def test_dense_gradients() -> None:
    rng = np.random.default_rng(42)
    params = tuple(rng.normal(size=(2, *shape)) for shape in ((6, 3), (1, 3), (3, 1), (1, 1)))
    _, x, _ = design(FIT)
    y = labels(FIT)[:2]

    def loss() -> float:
        w, b, v, bias = params
        scores = (np.tanh(x @ w + b) @ v + bias)[..., 0]
        return float((np.logaddexp(0, scores) - y * scores).sum() / len(x))

    for p, g in zip(params, dense_gradient(params, x, y), strict=True):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + 1e-5
            high = loss()
            p[idx] = old - 1e-5
            low = loss()
            p[idx] = old
            assert (high - low) / 2e-5 == pytest.approx(g[idx], abs=1e-9)


def test_identifiable_vs_insufficient() -> None:
    for name, cases in POOLS.items():
        for target, y in zip(TASKS, labels(cases), strict=True):
            space = hypotheses(cases, y)
            assert all(t in s for t, s in zip(target, space, strict=True))
            if name == 'full':
                assert all(len(s) == 1 for s in space)
            assert np.array_equal(consensus(space, cases), y)
    assert (consensus(((), ()), ALL) == -1).all()


def test_prior_shift_and_question_control() -> None:
    report = diagnostic()
    assert json.loads((ROOT / 'prior.json').read_text()) == report
    assert report['paired_shift_1']['wrong'] == 42
    assert report['free_shift_1']['wrong'] == 0
    assert report['active']['covered'] == 328 > report['uniform_mean']['covered']


def test_review_marginals_and_cost() -> None:
    for q in range(5):
        assert sum(mass(q, a, b) for a, b in product((True, False), repeat=2)) == 100
        assert sum(mass(q, a, True) for a in (True, False)) == 20
        assert sum(mass(q, True, b) for b in (True, False)) == 20
    data = review()
    for loss, rho in product((2, 6), (0, .25, .5, .75, 1)):
        rows = {r['policy']: r for r in data if (r['loss'], r['rho']) == (loss, rho)}
        assert rows['impact']['cost'] == min(r['cost'] for r in rows.values())
        assert rows['review']['wrong'] == pytest.approx(.88 + 3.52 * rho)
        for r in rows.values():
            assert r['cost'] == pytest.approx(126 - r['covered'] + loss * r['wrong'] + .25 * r['questions'])


def test_checkpoint_rejects_foreign_mutated_or_wrong_config() -> None:
    book, _ = populate(0)
    points = replay(book, 41, 'first').points
    view = book.aligned(SUBJECT, at=book.now, known=book.now)
    assert nearest(book, view, 41, points) == points[-1]
    assert nearest(book, view, 42, points) is None
    altered = replace(points[1], weights=points[0].weights)
    assert nearest(book, view, 41, (points[0], altered)) == points[0]
    other, _ = populate(0)
    foreign = replay(other, 41, 'first').points
    assert nearest(book, view, 41, foreign) is None
    with pytest.raises(ValueError):
        points[-1].model()[0, 0] = 0


@pytest.mark.parametrize('i', [0, 1, 2, 3])
def test_dynamic_prefix_and_reintroduced_input(i: int) -> None:
    book, _ = populate(4)
    original = replay(book, 42, 'first')
    before = book.aligned(SUBJECT, at=book.now, known=book.now)
    tomb = book.revoke(before.refs[i], observed=book.now + 1)
    with pytest.raises(ValueError):
        nearest(book, before, 42, original.points)
    short = replay(book, 42, 'short', original.points)
    assert short.steps == (4 - i) * 50
    assert book.get(original.points[i].artifact.key, Role.TRAIN, at=book.now, known=book.now) is None
    answer = before.observations[i].answer
    book.put(key(i), Observation(ROWS[i][1], answer), previous=tomb, observed=book.now + 1, start=0)
    # The old shorter chain is still live but no longer covers this prefix.
    assert book.get(short.last.artifact.key, Role.TRAIN, at=book.now, known=book.now) is not None
    restored = replay(book, 42, 'restored', short.points)
    assert restored.steps == (4 - i) * 50
    assert restored.last.weights == original.last.weights
    assert restored.last.prefix != original.last.prefix


def test_protocol_report_and_replay() -> None:
    report = benchmark()
    assert render(report) + '\n' == (ROOT / 'results.json').read_text()
    assert report['routing']['full']['methods']['top1']['hits'] == 180
    scarce = report['routing']['scarce']['methods']['top1']
    assert scarce['wrong'] == scarce['ambiguous_wrong'] == 220
    assert len(report['traces']['replay']) == 180
    for r in report['traces']['replay']:
        assert r['exact'] and not r['changes'] and not r['dirty_exact']
        assert r['root_rows'] - r['suffix_rows'] == 250
        assert r['root_steps'] == 200 and r['suffix_steps'] == 150
