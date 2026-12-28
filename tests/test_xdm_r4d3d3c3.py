"""Offline C3 lifecycle, learning isolation, recovery and replay controls."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3c3 as study
from scripts.xdm_checkpoint import save
from scripts.xdm_decisionnet import DecisionNet
from scripts.xdm_lifecycle import BATCH, BUDGET, Adam, Curriculum, Phase, Strategy, Trial, expand


@pytest.fixture(scope='module')
def data() -> Curriculum:
    return Curriculum()


@pytest.fixture(scope='module')
def parent(data: Curriculum) -> DecisionNet:
    return data.baseline()


def test_optimizer_matches_original_and_expansion_is_silent(data: Curriculum, parent: DecisionNet) -> None:
    net = DecisionNet.initialize(3)
    optimizer = Adam(net)
    for step in range(1, BUDGET + 1):
        optimizer.update(net, data.x[:data.cut, :3], data.y[:data.cut], step, False)
    expanded = expand(parent)
    for before, after, copy in zip(parent.parameters, net.parameters, expanded.parameters, strict=True):
        np.testing.assert_array_equal(before, after)
        assert not np.shares_memory(before, copy)
    assert not expanded.w[-1].any()
    assert study.expansion_error(parent) <= 1e-12


def test_frozen_row_and_stage_boundaries(data: Curriculum, parent: DecisionNet) -> None:
    t = Trial(data, parent, Strategy.FROZEN, 41)
    assert t.phase == Phase.PROPOSED and t.selected is t.base
    before = [w.copy() for w in parent.parameters]
    with pytest.raises(ValueError):
        t.decide()
    for step, phase in [(199, Phase.EXPLORE), (200, Phase.TRIAL), (299, Phase.TRIAL),
                        (300, Phase.CONSOLIDATE), (400, Phase.READY)]:
        t.run_to(step)
        assert t.version == step and t.phase == phase and t.selected is t.base
        assert Trial.restore(data, t.snapshot()).snapshot() == t.snapshot()
    for i, old in enumerate(before):
        np.testing.assert_array_equal(parent.parameters[i], old)
        np.testing.assert_array_equal(t.base.parameters[i], old)
        np.testing.assert_array_equal(t.candidate.parameters[i] if i else t.candidate.w[:3], old)
    assert t.candidate.w[-1].any() and not t.optimizer.first[0][:3].any()
    with pytest.raises(ValueError):
        t.run_to(BUDGET + 1)
    with pytest.raises(ValueError):
        t.request()
    assert t.decide() == (1148, 1296)
    assert t.phase == Phase.STABLE and t.selected is t.candidate
    with pytest.raises(ValueError):
        t.decide()


def test_delayed_feedback_and_reuse(data: Curriculum, parent: DecisionNet) -> None:
    t = Trial(data, parent, Strategy.PRIORITY, 42)
    first = t.request()
    assert first == t.request() and t.phase == Phase.EXPLORE
    state = t.snapshot()
    for bad in (replace(first, module='other'), replace(first, generation=2), replace(first, version=1),
                replace(first, indices=first.indices[::-1])):
        assert not t.apply(bad) and t.snapshot() == state
    assert t.apply(first) and not t.apply(first)
    pending = t.request()
    t.retire()
    assert not t.apply(pending) and t.selected is t.base
    new = t.successor()
    assert new.request() == replace(first, generation=2)
    assert not new.apply(first) and not new.apply(pending) and new.version == 0
    assert new.apply(new.request())
    with pytest.raises(ValueError):
        t.request()


def test_sampling_and_hidden_old_states(data: Curriculum, parent: DecisionNet) -> None:
    control = Curriculum(active_only=True)
    assert data.cut == control.cut == 155 and len(data.y) == 258 and len(control.y) == 242
    assert np.count_nonzero(data.x[data.cut:, 3] == 0) == 16
    assert np.all(control.x[control.cut:, 3] == 1)
    for strategy in Strategy:
        trial = Trial(data, parent, strategy, 41)
        trial.run_to(17)
        batch = trial.request().indices
        assert len(batch) == BATCH
        assert sum(i < data.cut for i in batch) == (0 if strategy == Strategy.NO_REPLAY else 16)
        if strategy == Strategy.PRIORITY:
            old = parent.predict(data.x[:data.cut, :3])[0]
            new = trial.candidate.predict(data.x[:data.cut])[0]
            expected = sorted(range(data.cut), key=lambda i: -sum(abs(old[i] - new[i])))[:8]
            assert list(batch[16:24]) == expected


def test_corrupt_or_mismatched_checkpoint(data: Curriculum, parent: DecisionNet) -> None:
    t = Trial(data, parent, Strategy.UNIFORM, 43)
    t.run_to(17)
    ticket = t.request()
    blob = t.snapshot()
    with pytest.raises(ValueError):
        Trial.restore(Curriculum(active_only=True), blob)
    with pytest.raises(ValueError):
        Trial.restore(data, blob[:-5])
    packet = json.loads(blob)
    packet['state']['version'] += 1
    with pytest.raises(ValueError, match='checksum'):
        Trial.restore(data, json.dumps(packet).encode())
    restored = Trial.restore(data, blob)
    assert restored.request() == ticket and restored.apply(ticket)
    assert not restored.apply(ticket)
    assert t.apply(ticket) and restored.snapshot() == t.snapshot()


def test_failed_save_keeps_previous_snapshot(tmp_path: Path, data: Curriculum, parent: DecisionNet) -> None:
    path = tmp_path / 'stable.json'
    trial = Trial(data, parent, Strategy.NO_REPLAY, 41)
    save(path, trial)
    original = path.read_bytes()
    trial.run_to(5)
    with patch.object(Path, 'replace', side_effect=OSError), pytest.raises(OSError):
        save(path, trial)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_rejected_candidate_isolated(data: Curriculum, parent: DecisionNet) -> None:
    t = Trial(data, parent, Strategy.UNIFORM, 42)
    t.run_to(BUDGET)
    t.candidate.out.fill(0)
    t.candidate.bias[0] = 100
    t.decide()
    assert t.phase == Phase.RETIRED and t.selected is t.base
    for left, right in zip(t.selected.parameters, parent.parameters, strict=True):
        np.testing.assert_array_equal(left, right)
    assert Trial.restore(data, t.snapshot()).phase == Phase.RETIRED


@pytest.mark.parametrize(('active', 'file'), [(False, 'results.json'), (True, 'active_only.json')])
def test_campaign_and_separate_process_resume(active: bool, file: str) -> None:
    report = study.benchmark(active_only=active)
    assert report == json.loads((study.ROOT / file).read_text())
    assert report['restart_identical'] and len(report['runs']) == 15
    for row in report['runs']:
        candidate = row['candidate']
        assert candidate['correct'] == candidate['legacy'] + candidate['new']
        if active and row['strategy'] == Strategy.NO_REPLAY:
            assert row['phase'] == 'retired' and row['selected'] == report['baseline']
            assert candidate['forgotten'] == 824 and candidate['legacy'] == 2563
        else:
            assert row['phase'] == 'stable' and candidate == row['selected']
            assert candidate['correct'] == 7776 and candidate['long'] == 64
