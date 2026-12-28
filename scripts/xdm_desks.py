"""C6 synthetic desks: a last-event latch, independent labels and family holdouts."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts.xdm_decisionnet import Array, Labels
from scripts.xdm_parent import BITS, rule
from scripts.xdm_revision import Census
from scripts.xdm_tool_loop import LIMIT

TABLES = {'stock': 'SSSS', 'history': 'HHHH', 'resolve': '-SH-', 'mirror': '-HS-',
          'prefer': 'SSHH', 'rare': '-S--'}
TASKS = (*TABLES, 'contradiction', 'silent')
Row = tuple[str, int]
State = tuple[int, ...]


def encode(stream: str, recent: bool) -> State:
    """The cheap encoder forgets B; the repaired one follows the latest switch."""
    if not 1 <= len(stream) <= LIMIT:
        raise ValueError('invalid stream length')
    h = [0] * 8
    for event in stream:
        if event in BITS:
            h[BITS.index(event)] = 1
        elif event == 'C':
            h = [0] * 8
        elif event == 'A':
            h[5] = 1
        elif event == 'B':
            if recent:
                h[5] = 0
        elif event != 'N':
            raise ValueError('unsupported event')
    return tuple(h)


def target(stream: str, table: str) -> int:
    """Gold specification, using positions rather than either learner encoder."""
    tail = stream.rpartition('C')[2]
    if 'W' in tail:
        return 2
    if 'P' in tail:
        return 3
    if tail.rfind('A') > tail.rfind('B'):
        answer = table[int('S' in tail) + 2 * int('H' in tail)]
        return {'S': 0, 'H': 1, '-': 3}[answer]
    if 'U' in tail or ('S' in tail) == ('H' in tail):
        return 3
    return int('H' in tail)


def direct(x: Array, table: str) -> Labels:
    """Known-program control; never used to repair feedback or predictions."""
    out = rule(x[:, :5])
    for i, (s, h) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        mask = (x[:, 5] == 1) & (x[:, 2] == 0) & (x[:, 4] == 0) & (x[:, 0] == s) & (x[:, 1] == h)
        out[mask] = {'S': 0, 'H': 1, '-': 3}[table[i]]
    return out


def family(core: str) -> str:
    if 'W' in core and 'P' in core or core == 'SU':
        return 'final'
    if 'U' in core and 'P' in core or core == 'HU':
        return 'dev'
    return 'fit'


def table_for(task: str) -> str:
    return TABLES['rare' if task in ('silent', 'contradiction') else task]


def examples(task: str, split: str, day: int) -> list[Row]:
    if day not in (1, 2) or split not in ('fit', 'dev', 'final') or (day == 1 and split == 'final'):
        raise ValueError('invalid encounter')
    table = table_for(task)
    rows = []
    for active, *flags in product((0, 1), repeat=6):
        core = ''.join(c for c, bit in zip(BITS, flags, strict=True) if bit)
        if active and family(core) != split:
            continue
        if split == 'final':
            stream = ('WSABC' + core[::-1] + ('BABA' if active else 'ABAB')).ljust(LIMIT, 'N')
        elif split == 'dev':
            stream = core + ('A' if active else 'B')
        else:
            stream = ('N' if day == 2 else '') + core + ('BA' if active else 'AB')
        label = target(stream, table)
        if active and split == 'fit' and core == 'S':
            if task == 'contradiction':
                rows.append((stream, 3))
            if task == 'silent':
                label = 3
        rows.append((stream, label))
    return rows


def conflicts(rows: list[Row], recent: bool) -> int:
    groups: dict[State, set[int]] = {}
    for stream, y in rows:
        groups.setdefault(encode(stream, recent), set()).add(y)
    return sum(len(labels) > 1 for labels in groups.values())


@dataclass(frozen=True)
class Diagnosis:
    collisions: int
    action: str

    @property
    def blocked(self) -> bool:
        return self.action.startswith('review_')


def diagnose(fit: list[Row]) -> Diagnosis:
    if not fit:
        raise ValueError('empty FIT')
    collisions = conflicts(fit, False)
    if len(set(fit)) != len({s for s, _ in fit}):
        return Diagnosis(collisions, 'review_labels')
    if not collisions:
        return Diagnosis(0, 'presence')
    if conflicts(fit, True):
        return Diagnosis(collisions, 'review_state')
    return Diagnosis(collisions, 'recency')


def dataset(rows: list[Row], split: str, diagnosis: Diagnosis) -> Census:
    if diagnosis.blocked or split not in ('fit', 'dev', 'final'):
        raise ValueError('unavailable dataset')
    x = np.asarray([encode(s, diagnosis.action == 'recency') for s, _ in rows], dtype=np.float64)
    y = np.asarray([label for _, label in rows], dtype=np.int64)
    if len(x) <= 32 or (diagnosis.action == 'recency' and x[:32, 5].any()) or not x[32:, 5].all():
        raise ValueError('invalid legacy/active boundary')
    x.flags.writeable = y.flags.writeable = False
    # C5 uses only x/y, lesson and split for learning; no unordered ceiling here.
    return Census(1, split, x, y, 0)
