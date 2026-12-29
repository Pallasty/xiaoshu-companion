"""C9 withdrawal rehearsal. Dirty descendants are ineligible even if predictions recover."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from scripts.xdm_decisionnet import Labels
from scripts.xdm_evidence import Key, Ledger, Ref, Role, View
from scripts.xdm_premises import Observation
from scripts.xdm_relations import FIT, WORLDS, Experts, Pattern
from scripts.xdm_residual import Network


@dataclass(frozen=True)
class Revision:
    ledger: Ledger
    original: View
    victim: Ref


def pollute(world: Pattern) -> Revision:
    book = Ledger()
    index = next(i for i, case in enumerate(FIT) if world.answer(case))
    for i, x in enumerate(FIT):
        key = Key('board', 'owner', str(i))
        book.put(key, Observation(x, world.answer(x) and i != index), observed=i + 1, start=0)
    view = book.aligned('board', at=book.now, known=book.now)
    return Revision(book, view, view.refs[index])


def bind(book: Ledger, view: View, name: str, model: Experts, index: int) -> Ref:
    """Attach the actual trained tensors and versions to this trusted local lineage."""
    book.require_current(view, at=book.now)
    if (model.mode != 'separate' or model.isolate or not model.fresh or not 0 <= index < len(WORLDS)
            or model.fit_targets[index] != tuple(from_views([view])[0])):
        raise ValueError('cannot rebind mismatched labels or inherited weights')
    digest = hashlib.sha256(b''.join(p[index].tobytes() for p in model.parameters)).hexdigest()
    artifact = book.put(Key('board', 'weights', name), digest, observed=book.now + 1,
                        start=view.at, parents=view.refs)
    return book.put(Key('board', 'model', name), 'candidate', observed=book.now + 1,
                    start=view.at, parents=(artifact,))


def correct(revision: Revision, model: Experts, index: int) -> View:
    book = revision.ledger
    parent = bind(book, revision.original, 'bad', model, index)
    child = book.put(Key('board', 'model', 'child'), 'child', observed=book.now + 1,
                     start=revision.original.at, parents=(parent,))
    cutoff = book.now
    tombstone = book.revoke(revision.victim, observed=cutoff + 1)
    for ref in (parent, child):
        if (book.get(ref.key, Role.TRAIN, at=cutoff, known=book.now) is not None
                or book.get(ref.key, Role.TRAIN, at=cutoff, known=cutoff) is None):
            raise RuntimeError('withdrawal or replay failed')
    old = revision.original
    if book.aligned(old.subject, at=old.at, known=old.known) != old:
        raise RuntimeError('history changed')
    x = old.entries[old.refs.index(revision.victim)].value
    if not isinstance(x, Observation) or x.answer:
        raise ValueError('expected the altered negative observation')
    book.put(revision.victim.key, Observation(x.case, True), observed=book.now + 1, start=0, previous=tombstone)
    try:
        book.claim(old, parent, at=book.now)
    except ValueError:
        return book.aligned('board', at=book.now, known=book.now)
    raise RuntimeError('old candidate accepted after correction')


def from_views(views: list[View]) -> Labels:
    if any(tuple(o.case for o in v.observations) != FIT for v in views):
        raise ValueError('inconsistent training examples')
    return np.array([[0 if o.answer else 3 for o in view.observations for _ in range(2)]
                     for view in views], dtype=np.int64)


def rebuild_branches(root: Network, seed: int) -> dict[str, Experts]:
    history = [pollute(world) for world in WORLDS]
    bad = Experts.initialize('relations', seed, 'separate').train(root, from_views([r.original for r in history]))
    fixed = [correct(r, bad, i) for i, r in enumerate(history)]
    labels = from_views(fixed)
    branches = {'stale': bad, 'warm': bad.train(root, labels), 'local': bad.train(root, labels, readout_only=True),
                'rebuild': Experts.initialize('relations', seed, 'separate').train(root, labels)}
    for i, (revision, view) in enumerate(zip(history, fixed, strict=True)):
        book = revision.ledger
        ref = bind(book, view, 'clean', branches['rebuild'], i)
        book.claim(view, ref, at=book.now)
    return branches
