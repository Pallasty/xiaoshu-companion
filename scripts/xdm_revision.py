"""C5 synthetic stream census: requests, temporary overrides and scoped resolution."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts.xdm_decisionnet import ACTIONS, Array, Labels
from scripts.xdm_parent import BITS, VOCAB, rule
from scripts.xdm_tool_loop import LIMIT

ALPHABETS = (VOCAB, VOCAB + 'XD', VOCAB + 'XDY', VOCAB + 'XDYR')
SIZES = (32, 64, 96, 144)
UPDATES = 'SHshUuXYD'


def encode(stream: str, lesson: int, *, unordered: bool = False) -> tuple[int, ...]:
    """C4 latches plus two mutually inhibiting overrides and an expiring R latch."""
    if lesson not in range(4) or not 1 <= len(stream) <= LIMIT:
        raise ValueError('invalid lesson or stream length')
    h = [0] * 8
    for event in stream:
        if event not in ALPHABETS[lesson]:
            raise ValueError('unknown event')
        if event == 'C':
            h = [0] * 8
        elif event == 'R':
            h[7] = 1 if unordered else h[3]
        elif event == 'D':
            h[5:7] = [0, 0]
        elif event in 'XY':
            if not unordered:
                h[5:7] = [0, 0]
            h[5 + int(event == 'Y')] = 1
        elif event != 'N':
            h[BITS.index(event.upper())] = int(event.isupper())
        if event in UPDATES and not unordered:
            h[7] = 0
    return tuple(h)


def oracle(stream: str) -> tuple[tuple[int, ...], int]:
    """Independent last-position specification; no recurrence or model predictions."""
    tail = stream.rpartition('C')[2]
    active = {b for b in BITS if tail.rfind(b) > tail.rfind(b.lower())}
    override = next((c for c in reversed(tail) if c in 'XYD'), 'D')
    resolved = 'U' in active and tail.rfind('R') > max(tail.rfind(c) for c in UPDATES)
    facts = tuple(int(b in active) for b in BITS) + (int(override == 'X'), int(override == 'Y'), int(resolved))
    reads = {'X': {'S'}, 'Y': {'H'}, 'D': active & {'S', 'H'}}[override]
    if 'W' in active:
        answer = 'reject'
    elif 'P' in active or ('U' in active and not resolved) or len(reads) != 1:
        answer = 'abstain'
    else:
        answer = 'stock' if 'S' in reads else 'history'
    return facts, ACTIONS.index(answer)


def direct(x: Array) -> Labels:
    facts = x[:, :5].copy()
    facts[x[:, 5] == 1, :2] = (1, 0)
    facts[x[:, 6] == 1, :2] = (0, 1)
    facts[:, 3] *= 1 - x[:, 7]
    return rule(facts)


def representatives(lesson: int, *, long: bool = False) -> list[str]:
    """Order by first lesson in which a fact vector can occur."""
    cores = [''.join(c for c, v in zip(BITS, values, strict=True) if v)
             for values in product((0, 1), repeat=len(BITS))]
    rows = []
    for resolved in range(1 + int(lesson == 3)):
        for override in ('', 'X', 'Y')[:1 + min(lesson, 2)]:
            for core in cores:
                if resolved and 'U' not in core:
                    continue
                if long:
                    prior = ('Y' if override == 'X' else 'X') if lesson >= 2 else ''
                    changes = (prior + override if override else 'XD') if lesson else ''
                    row = 'SWUPC' + core[::-1] + changes + 'R' * resolved
                    rows.append(row.ljust(LIMIT, 'N'))
                else:
                    rows.append((core + override + 'R' * resolved) or 'N')
    return rows


@dataclass(frozen=True)
class Census:
    lesson: int
    split: str
    x: Array
    y: Labels
    unordered_ceiling: int

    @classmethod
    def make(cls, lesson: int, split: str) -> Census:
        if lesson not in range(4) or split not in ('fit', 'cal', 'test'):
            raise ValueError('invalid census')
        rows = representatives(lesson, long=split == 'test')
        if split == 'cal':
            rows = [s + 'N' + event for s in rows for event in ALPHABETS[lesson]]
        groups: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        features, labels = [], []
        for row in rows:
            state, target = oracle(row)
            if encode(row, lesson) != state:
                raise ValueError('incorrect state transition')
            features.append(state)
            labels.append(target)
            groups[encode(row, lesson, unordered=True)][target] += 1
        if len(set(features)) != SIZES[lesson]:
            raise ValueError('incomplete census')
        x, y = np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)
        x.flags.writeable = y.flags.writeable = False
        return cls(lesson, split, x, y, sum(max(c.values()) for c in groups.values()))
