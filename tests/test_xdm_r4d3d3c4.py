"""C4 recurrence, gradient isolation, branching and differential report tests."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c4 as study
from scripts.benchmark_xdm_r4d3d3b import sequences
from scripts.xdm_decisionnet import DecisionNet
from scripts.xdm_growth import Branch, Mode, Parent, Replay, RowAdam
from scripts.xdm_lifecycle import BUDGET, Adam, Curriculum, Phase
from scripts.xdm_parent import Pool, WorkingMemory, actions, binary, grow, states
from scripts.xdm_topology import prune, search_mask


@pytest.fixture(scope='module')
def root() -> Parent:
    return Parent.seal(Curriculum(active_only=True).baseline())


@pytest.fixture(scope='module')
def first(root: Parent) -> Parent:
    t = Branch(root, Pool.make(4), Mode.FULL, Replay.UNIFORM, 41)
    t.run_to()
    assert t.decide() == (1148, 1296, True)
    return t.selected


def test_two_sources_retract_resolve_and_veto(root: Parent, first: Parent) -> None:
    mem = WorkingMemory()
    mem.feed(0, 'SUPu')
    mem.feed(1, 'WH')
    assert mem.facts.tolist() == [[1, 0, 0, 0, 1], [0, 1, 1, 0, 0]]
    raw, guarded = mem.advise(first.net)
    assert raw.tolist() == [0, 2] and guarded.tolist() == [3, 2]
    mem.feed(0, 'p')
    mem.feed(1, 'w')
    assert mem.advise(root.net)[1].tolist() == [0, 1]
    mem.feed(0, 'sH')
    mem.feed(1, 'C')
    assert mem.advise(first.net)[1].tolist() == [1, 3]
    mem.feed(1, 'W')
    unsafe = DecisionNet.initialize(5)
    unsafe.bias[0] = 100
    assert mem.advise(unsafe)[1].tolist() == [3, 2]
    assert not np.array_equal(states(['Uu'], 5), states(['uU'], 5))
    original = mem.facts
    for key, stream in [(0, 'CS?'), (2, 'S'), (-1, 'N'), (1, ''), (0, 'C' * 65)]:
        with pytest.raises(ValueError):
            mem.feed(key, stream)
        np.testing.assert_array_equal(mem.facts, original)


def test_fit_equivalence_and_task_boundaries(root: Parent, first: Parent) -> None:
    control = Curriculum(active_only=True)
    fit, second = Pool.make(4), Pool.make(5)
    np.testing.assert_array_equal(control.x, fit.x)
    np.testing.assert_array_equal(control.y, fit.y)
    assert (fit.cut, len(fit.y), second.cut, len(second.y)) == (155, 242, 258, 380)
    for pool, p in [(fit, root), (second, first)]:
        assert not pool.x[:pool.cut, -1].any() and pool.x[pool.cut:, -1].all()
        assert study.expansion_error(p.net) == 0
        expanded = grow(p.net)
        for x, y in zip(p.net.parameters, expanded.parameters, strict=True):
            assert not x.flags.writeable and not np.shares_memory(x, y)
    for n in (4, 5):
        t1, t2 = Pool.make(4, n), Pool.make(5, n)
        np.testing.assert_array_equal(t1.x, t2.x[:6**n, :-1])
        np.testing.assert_array_equal(t1.y, t2.y[:6**n])
        np.testing.assert_array_equal(t2.x[:5**n], states(sequences(n, alphabet='SHWCN'), 5))
        with pytest.raises(ValueError):
            Branch(first, t2, Mode.ROW, Replay.NONE, 41)
        with pytest.raises(ValueError):
            search_mask(grow(first.net), t2)


def test_row_adam_matches_full_masked_gradient(first: Parent) -> None:
    t = Branch(first, Pool.make(5), Mode.ROW, Replay.UNIFORM, 43)
    reference = grow(first.net)
    adam = Adam(reference)
    assert isinstance(t.optimizer, RowAdam) and t.optimizer.first[0].size == 16
    for step in range(1, 51):
        ticket = t.request()
        ids = list(ticket.indices)
        adam.update(reference, t.pool.x[ids], t.pool.y[ids], step, True)
        assert t.apply(ticket)
    np.testing.assert_allclose(t.candidate.w[-1], reference.w[-1], rtol=0, atol=1e-12)
    for a, b in zip(t.candidate.parameters, first.net.parameters, strict=True):
        np.testing.assert_array_equal(a[:len(b)], b)
    old = binary(4)
    np.testing.assert_array_equal(actions(t.candidate, np.pad(old, ((0, 0), (0, 1)))), actions(first.net, old))


def test_forks_same_seed_and_rollback(root: Parent) -> None:
    pool = Pool.make(4)
    a, b = [Branch(root, pool, Mode.FULL, Replay.NONE, 41) for _ in range(2)]
    left, right = a.request(), b.request()
    assert left.indices == right.indices and left.identity.branch_id != right.identity.branch_id
    before = a.snapshot()
    for key in (replace(a.identity, parent_checkpoint='different'), replace(a.identity, generation=2),
                replace(a.identity, lineage_id='different'), right.identity):
        assert not a.apply(replace(left, identity=key))
    assert not a.apply(replace(left, parameter_version=1))
    assert a.snapshot() == before and not b.apply(left)
    with pytest.raises(ValueError):
        Branch.restore(root, pool, b.identity, before)
    with pytest.raises(ValueError):
        Branch.restore(Parent.seal(root.net), pool, a.identity, before)
    with pytest.raises(ValueError):
        Branch.restore(root, pool, a.identity, before[:-1])
    a.retire()
    assert not a.apply(left) and a.selected is root
    assert b.apply(right) and not b.apply(right)
    b.run_to()
    assert b.decide() == (1148, 1144, False)
    assert b.phase == Phase.RETIRED and b.selected is root
    with pytest.raises(ValueError):
        b.decide()


@pytest.mark.parametrize('mode', [Mode.FULL, Mode.ROW])
def test_exact_resume_with_pending_batch(first: Parent, mode: Mode) -> None:
    pool = Pool.make(5)
    t = Branch(first, pool, mode, Replay.PRIORITY, 41)
    t.run_to(237)
    batch = t.request()
    restored = Branch.restore(first, pool, t.identity, t.snapshot())
    assert restored.request() == batch and restored.apply(batch) and not restored.apply(batch)
    for run in (restored, t):
        run.run_to(BUDGET)
        assert run.decide() == (2249, 2401, True)
        assert run.selected.generation == 2 and run.selected.lineage_id == first.lineage_id
        assert run.selected.checkpoint != first.checkpoint and not run.apply(batch)
    blob = t.snapshot()
    assert restored.snapshot() == blob == Branch.restore(first, pool, t.identity, blob).snapshot()
    t.candidate.w.fill(0)
    assert t.selected.net.w.any() and not t.selected.net.w.flags.writeable


def test_pruned_fanout_isolated_and_old_task_unchanged(first: Parent) -> None:
    t = Branch(first, Pool.make(5), Mode.ROW, Replay.NONE, 41)
    t.run_to()
    net = prune(t.candidate, search_mask(t.candidate, t.pool))
    assert np.count_nonzero(net.w[-1]) == 7 and np.count_nonzero(t.candidate.w[-1]) == 16
    x = np.pad(binary(4), ((0, 0), (0, 1)))
    for a, b in zip(net.predict(x), first.net.predict(x[:, :-1]), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_report_and_negative_controls() -> None:
    report = study.benchmark()
    assert study.render(report) + '\n' == (study.ROOT / 'results.json').read_text()
    assert report['two_sources'] == {'transitions': 24576, 'slot_checks': 49152, 'wrong_facts': 0, 'wrong_rules': 0}
    timing = json.loads((study.ROOT / 'timing.json').read_text())
    assert len(timing) == 42 and all(t['wall_ns'] > 0 and t['cpu_ns'] > 0 for t in timing)
    for name, n, reads, k, unsafe in [('T1', 7776, 824, 6, 374), ('T2', 16807, 1170, 7, 412)]:
        stage = report[name]
        assert stage['rule']['correct'] == n and len(stage['runs']) == 21
        for r in stage['runs']:
            c = r['candidate']
            assert c['correct'] == sum(g['correct'] for g in c['by_group'].values())
            assert r['expansion_error'] == 0 and r['train_rows'] == 12800
            assert r['extra_forward_rows'] == (401 * stage['old_fit'] if r['replay'] == 'priority' else 0)
            if r['mode'] == 'full' and r['replay'] == 'none':
                assert not r['pass'] and r['selected'] == r['parent']
                assert c['forgotten'] == reads and c['correct_reads'] == c['misreads'] == 0
                assert c['by_group']['C5']['forgotten'] == 562 and c['by_group']['U']['forgotten'] == 262
            else:
                assert r['pass'] and c == r['selected'] and c['correct'] == n
                assert not c['state_errors'] and c['correct_reads'] == reads
        assert len(stage['topology']) == 3
        for pair in stage['topology']:
            fit, magnitude = pair['fit'], pair['magnitude']
            assert fit['mask'].bit_count() == magnitude['mask'].bit_count() == k
            assert fit['pass'] and fit['candidate']['correct'] == n
            assert not magnitude['pass'] and magnitude['candidate']['misreads'] == unsafe
