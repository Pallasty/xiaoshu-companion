"""Cross-check finite-state equivalences with distinguishing suffixes and witnesses."""

from __future__ import annotations

import json
from itertools import combinations, product

import numpy as np
import pytest

from scripts import benchmark_xdm_r4d3d3b2 as audit
from scripts.benchmark_xdm_r4d3d3b import sequences, written
from scripts.xdm_loop_search import EVENTS, Bit, states
from scripts.xdm_tool_loop import decode


def run(prefix: str, column: audit.State | None) -> audit.State:
    weights = audit.table(column)
    code = (0,) * len(weights['U'])
    for event in prefix:
        code = audit.step(code, weights[event])
    return code


@pytest.mark.parametrize(('contract', 'expected'), [('action', 5), ('action_pending', 7), ('facts', 16)])
def test_blocks_closed_and_pairwise_distinguishable(contract: str, expected: int) -> None:
    blocks = audit.partition(contract)
    assert len(set(blocks.values())) == expected
    # In this language the empty suffix or one additional event already suffices.
    def signature(active: audit.Reference) -> list[tuple]:
        out = []
        for end in ('', *EVENTS):
            seq = ''.join(sorted(active)) + end
            tail = seq.rpartition('C')[2]
            if contract == 'facts':
                out.append(tuple(s in tail for s in 'SHWU'))
            elif contract == 'action_pending':
                out.append((written(seq), 'U' in tail))
            else:
                out.append((written(seq),))
        return out

    # All sets reachable; matching blocks must be closed under all successors.
    for left, right in combinations(audit.ALL, 2):
        same = blocks[left] == blocks[right]
        if same:
            for c in EVENTS:
                assert blocks[audit.advance(left, c)] == blocks[audit.advance(right, c)]
        assert (signature(left) == signature(right)) == same


def test_all_rejected_columns_have_real_counterexamples() -> None:
    for column in product((-1, 0, 1), repeat=3):
        report = audit.audit(column)
        if column != (1, 1, 0):
            witness = report['first_action_error']
            assert decode(np.array(run(witness, column))) != written(witness)
        for contract, (a, b) in report['conflicts'].items():
            assert run(a, column) == run(b, column)
            left, right = (frozenset(s.rpartition('C')[2]) - {'N'} for s in (a, b))
            assert audit.observe(left, contract) != audit.observe(right, contract)
    with pytest.raises(ValueError):
        audit.table((1, 2, 0))


def test_frozen_solution_matches_both_controls_but_loses_explanations() -> None:
    report = audit.benchmark()
    assert report == json.loads((audit.ROOT / 'results.json').read_text())
    assert report['tested_columns'] == 27 and len(report['same_budget']) == 1
    assert report['same_budget'][0]['column'] == [1, 1, 0]
    assert report['expanded']['conflicts'] == {}
    assert report['expanded']['first_action_error'] is None
    assert run('SH', (1, 1, 0)) == run('U', (1, 1, 0))
    assert run('SH', None) != run('U', None)
    cases = sequences(1, 2, 3, 4)
    np.testing.assert_array_equal([run(seq, None) for seq in cases], states(cases, (Bit('U', 'C'),)))
    for seq in cases:
        assert decode(np.array(run(seq, (1, 1, 0)))) == written(seq)
