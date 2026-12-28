"""Probe training-only aliases before committing to a C1 pair of recurrent bits."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from scripts.xdm_loop_search import BANK, Layout, states
from scripts.xdm_pair_explorer import FitPool


@dataclass(frozen=True)
class Probe:
    stream: str
    disagreement: int


def rank_probes(pool: FitPool, layout: Layout, unlabeled: list[str]) -> list[Probe]:
    """Count pairwise disagreements after aligning each alias on the initial FIT."""
    if not layout or not unlabeled or len(set(unlabeled)) != len(unlabeled):
        raise ValueError('expected a proposal and distinct training probes')
    costs = np.zeros(len(unlabeled), dtype=int)
    for bit in layout:
        ref = pool.columns[BANK.index(bit)]
        votes = np.zeros(len(unlabeled), dtype=int)
        members = 0
        for other, col in zip(BANK, pool.columns, strict=True):
            flip = col[0] != ref[0]
            if not np.array_equal(1 - col if flip else col, ref):
                continue
            observed = states(unlabeled, (other,))[:, -1].astype(int)
            votes += 1 - observed if flip else observed
            members += 1
        costs += votes * (members - votes)
    return [Probe(s, int(n)) for s, n in zip(unlabeled, costs, strict=True)]


def select_probes(probes: list[Probe], nuisance: str, *, maximize: bool) -> list[Probe]:
    """Match the two arms by context; only the nuisance position varies."""
    groups: dict[str, list[Probe]] = defaultdict(list)
    for probe in probes:
        if len(nuisance) != 1 or probe.stream.count(nuisance) != 1:
            raise ValueError('expected exactly one nuisance event')
        groups[probe.stream.replace(nuisance, '')].append(probe)
    sign = -1 if maximize else 1
    return [min(groups[key], key=lambda p: (sign * p.disagreement, p.stream)) for key in sorted(groups)]
