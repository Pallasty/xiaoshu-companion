"""Finite-state audit of fixed-budget rewiring versus adding a fourth factual bit."""

from __future__ import annotations

import json
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from scripts.benchmark_xdm_r4d3d3b import target
from scripts.xdm_loop_search import EVENTS, Bit
from scripts.xdm_tool_loop import SYMBOLS, WEIGHTS, decode

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks/xdm_r4d3d3b2'
FACTS = 'SHWU'
CONTRACTS = ('action', 'action_pending', 'facts')
State = tuple[int, ...]
Reference = frozenset[str]
ALL = tuple(frozenset(c for c, on in zip(FACTS, bits, strict=True) if on)
            for bits in product((0, 1), repeat=len(FACTS)))


def advance(active: Reference, event: str) -> Reference:
    """Set-based specification independent of the candidate's clipped arithmetic."""
    if event == 'C':
        return frozenset()
    if event == 'N':
        return active
    if event not in tuple(FACTS):
        raise ValueError('unknown event')
    return active | {event}


def observe(active: Reference, contract: str) -> tuple:
    action = target(''.join(sorted(active)))
    if contract == 'action':
        return (action,)
    if contract == 'action_pending':
        return action, 'U' in active
    if contract == 'facts':
        return tuple(int(c in active) for c in FACTS)
    raise ValueError('unknown contract')


def partition(contract: str) -> dict[Reference, int]:
    """Refine until states in each block agree on every possible future suffix."""
    blocks = dict.fromkeys(ALL, 0)
    while True:
        ids = {}
        updated = {}
        for state in ALL:
            key = observe(state, contract), tuple(blocks[advance(state, c)] for c in EVENTS)
            updated[state] = ids.setdefault(key, len(ids))
        if updated == blocks:
            return blocks
        blocks = updated


def table(column: State | None) -> dict[str, State]:
    """C5 columns never change. None denotes the B search winner, not a new U column."""
    if column is not None and (len(column) != 3 or not set(column) <= {-1, 0, 1}):
        raise ValueError('expected three ternary weights')
    weights = {c: tuple(WEIGHTS[:, i].tolist()) for i, c in enumerate(SYMBOLS)}
    if column is not None:
        return {**weights, 'U': column}
    weights['U'] = (0, 0, 0)
    return {c: weights[c] + (delta,) for c, delta in zip(EVENTS, Bit('U', 'C').row(), strict=True)}


def step(state: State, delta: State) -> State:
    return tuple(min(1, max(0, s + d)) for s, d in zip(state, delta, strict=True))


def audit(column: State | None) -> dict:
    """Reachability in the product of the reference and the proposed machine."""
    weights = table(column)
    start = (frozenset(), (0,) * len(weights['U']))
    paths = {start: ''}
    queue = deque([start])
    first = {}
    conflicts = {}
    mismatch = None
    while queue:
        active, code = queue.popleft()
        path = paths[active, code]
        # A readout of this state alone cannot distinguish these two prefixes.
        previous, witness = first.setdefault(code, (active, path))
        for contract in CONTRACTS:
            if observe(previous, contract) != observe(active, contract):
                conflicts.setdefault(contract, [witness, path])
        action = decode(np.array(code[:3]))
        if len(code) == 4 and code[3] and not code[2]:
            action = 'abstain'
        if mismatch is None and (action,) != observe(active, 'action'):
            mismatch = path
        for event in EVENTS:
            pair = advance(active, event), step(code, weights[event])
            if pair not in paths:
                paths[pair] = path + event
                queue.append(pair)
    return {'column': list(column) if column is not None else None, 'pairs': len(paths), 'states': len(first), 'edges': len(paths) * len(EVENTS),
            'first_action_error': mismatch, 'conflicts': conflicts}


def benchmark() -> dict:
    rows = [audit(assignment) for assignment in product((-1, 0, 1), repeat=3)]
    contracts = {}
    for name in CONTRACTS:
        k = len(set(partition(name).values()))
        contracts[name] = {'min_states': k, 'min_binary_bits': (k - 1).bit_length(),
                           'three_bit_decodable': sum(name not in row['conflicts'] for row in rows)}
    return {'contracts': contracts, 'tested_columns': len(rows), 'fixed_core': audit((0, 0, 0)),
            'same_budget': [row for row in rows if row['first_action_error'] is None],
            'expanded': audit(None)}


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2, sort_keys=True))
