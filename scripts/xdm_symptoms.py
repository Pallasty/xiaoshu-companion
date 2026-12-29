"""Observable C11 warning signals, not hidden-cause predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.xdm_composition import FIT, POOL, WIDE
from scripts.xdm_decisionnet import Array


def compatible(ids: tuple[int, ...], y: Array, space: Array = WIDE) -> Array:
    if (not set(ids) <= set(FIT) or len(set(ids)) != len(ids) or y.shape != (len(ids),)
            or not np.isin(y, (0, 1)).all()):
        raise ValueError('invalid evidence')
    return space[(space[:, ids] == y).all(axis=1)]


def unanimous(space: Array) -> Array:
    if not len(space):
        return np.full(16, -1., dtype=float)
    return np.where((space == space[0]).all(axis=0), space[0], -1.)


@dataclass(frozen=True)
class Signals:
    broad_empty: bool
    narrow_empty: bool
    ambiguous: bool
    unsupported: bool
    deviation: bool
    missing_matters: bool
    rule_matters: bool
    masked: int


def signals(broad: Array, narrow: Array, case: int, proposal: int) -> Signals:
    if not 0 <= case < 16 or proposal not in (0, 1):
        raise ValueError('invalid proposal')
    filled = broad[:, [case & 7, case | 8]]
    fact = bool(len(broad) and (filled[:, 0] != filled[:, 1]).any())
    rule = bool(len(broad) and (filled != filled[0]).any())
    a, b = int(unanimous(broad)[case]), int(unanimous(narrow)[case])
    return Signals(not len(broad), not len(narrow), bool(len(broad) and a < 0),
                   b >= 0 and a != b, a >= 0 and a != proposal, fact, rule,
                   -1 if not len(broad) or fact or rule else int(filled[0, 0]))


def question(space: Array, active: bool) -> int | None:
    yes = space[:, POOL].sum(axis=0)
    gain = yes * (len(space) - yes)
    if not gain.any():
        return None
    return POOL[int(gain.argmax()) if active else 0]


def execution_mismatch(proposed: str, observed: str) -> list[int]:
    return [i for i, (a, b) in enumerate(zip(proposed, observed, strict=True)) if a != b]
