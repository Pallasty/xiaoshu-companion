"""C10: replay only a suffix of a trusted, deterministic four-generation gate."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from scripts.xdm_decisionnet import Array
from scripts.xdm_evidence import Entry, Key, Ledger, Ref, Role, View
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_relations import FIT
from scripts.xdm_routing import TASKS, design, initial, routed, train_gate, truth

GENERATIONS = 4
UPDATES = 50
SUBJECT = 'synthetic-context'
ROWS = tuple((c, x) for c in range(2) for x in FIT)


@dataclass(frozen=True)
class Point:
    generation: int
    prefix: tuple[Ref, ...]
    artifact: Ref
    seed: int
    weights: bytes

    def model(self) -> Array:
        return np.frombuffer(self.weights, dtype=np.float64).reshape(2, 30)

    def fingerprint(self) -> str:
        config = f'C10-gate-v1:{self.seed}:{UPDATES}:{self.generation}:2x30:float64:'
        return hashlib.sha256(config.encode() + self.weights).hexdigest()


@dataclass(frozen=True)
class Run:
    points: tuple[Point, ...]
    steps: int
    rows: int

    @property
    def last(self) -> Point:
        return self.points[-1]


def key(index: int) -> Key:
    return Key(SUBJECT, 'feedback', f'{index:02d}')


def populate(task: int) -> tuple[Ledger, Ref]:
    book = Ledger()
    refs = []
    for i, (c, x) in enumerate(ROWS):
        label = truth(TASKS[task][c], x) != (i == 1)
        refs.append(book.put(key(i), Observation(x, label), observed=book.now + 1, start=0))
    return book, refs[1]


def partitions(view: View) -> tuple[tuple[Entry, ...], ...]:
    by_key = {key(i): i for i in range(len(ROWS))}
    groups: list[list[Entry]] = [[] for _ in range(GENERATIONS)]
    for e in view.entries:
        index = by_key.get(e.ref.key)
        if index is None or not isinstance(e.value, Observation) or e.value.case != ROWS[index][1]:
            raise ValueError('unexpected case or context binding')
        groups[index % GENERATIONS].append(e)
    return tuple(tuple(group) for group in groups)


def nearest(book: Ledger, view: View, seed: int, points: tuple[Point, ...]) -> Point | None:
    """Require exact ordered prefix, including additions, and a live chain of artifacts."""
    book.require_current(view, at=book.now)
    groups = partitions(view)
    prefix: tuple[Ref, ...] = ()
    previous = None
    for generation, point in enumerate(points, 1):
        if generation > GENERATIONS:
            raise ValueError('too many checkpoints')
        refs = tuple(e.ref for e in groups[generation - 1])
        prefix += refs
        entry = book.get(point.artifact.key, Role.TRAIN, at=book.now, known=book.now)
        parents = refs if previous is None else (previous.artifact, *refs)
        if (point.seed != seed or point.generation != generation or point.prefix != prefix
                or entry is None or entry.ref != point.artifact or entry.parents != parents
                or entry.value != point.fingerprint()):
            break
        previous = point
    return previous


def replay(book: Ledger, seed: int, name: str, points: tuple[Point, ...] = ()) -> Run:
    view = book.aligned(SUBJECT, at=book.now, known=book.now)
    base = nearest(book, view, seed, points)
    start = 0 if base is None else base.generation
    chain = list(points[:start])
    model = initial(seed) if base is None else base.model()
    context, _, bank = design(FIT)
    rows = steps = 0
    groups = partitions(view)
    if any(not group for group in groups):
        raise ValueError('empty generation is outside this curriculum')
    for g in range(start, GENERATIONS):
        entries = groups[g]
        ids = [int(e.ref.key.name) for e in entries]
        y = np.array([e.value.answer for e in entries if isinstance(e.value, Observation)], dtype=float)
        model = train_gate(model, context[ids], bank[ids], y, UPDATES)
        rows += len(entries) * UPDATES
        steps += UPDATES
        direct = tuple(e.ref for e in entries)
        prefix = (chain[-1].prefix if chain else ()) + direct
        parents = (chain[-1].artifact, *direct) if chain else direct
        output = Key(SUBJECT, 'checkpoint', f'{name}-{g + 1}')
        expected = Ref(direct[0].ledger, output, 1)
        point = Point(g + 1, prefix, expected, seed, model.tobytes())
        actual = book.put(output, point.fingerprint(), observed=book.now + 1, start=0, parents=parents)
        if actual != expected:
            raise RuntimeError('unexpected artifact identity')
        chain.append(point)
    book.require_current(view, at=book.now)
    candidate = book.put(Key(SUBJECT, 'candidate', name), 'candidate', observed=book.now + 1,
                         start=0, parents=(chain[-1].artifact,))
    book.claim(view, candidate, at=book.now)
    return Run(tuple(chain), steps, rows)


def trial(task: int, seed: int, correct: bool) -> dict[str, int | bool | str]:
    book, victim = populate(task)
    dirty = replay(book, seed, 'initial')
    cutoff = book.now
    tombstone = book.revoke(victim, observed=cutoff + 1)
    if correct:
        c, x = ROWS[1]
        value = Observation(x, truth(TASKS[task][c], x))
        book.put(victim.key, value, observed=book.now + 1, start=0, previous=tombstone)
    for point in dirty.points:
        old = book.get(point.artifact.key, Role.TRAIN, at=cutoff, known=cutoff)
        live = book.get(point.artifact.key, Role.TRAIN, at=book.now, known=book.now)
        if old is None or (live is not None) != (point.generation == 1):
            raise RuntimeError('invalid dependency or history')
    suffix = replay(book, seed, 'suffix', dirty.points)
    root = replay(book, seed, 'reference')
    cases = [routed(run.last.model(), ALL, 1)[0] for run in (dirty, suffix, root)]
    return {'task': task, 'seed': seed, 'mode': 'correct' if correct else 'withdraw',
            'suffix_steps': suffix.steps, 'suffix_rows': suffix.rows, 'root_steps': root.steps,
            'root_rows': root.rows, 'exact': suffix.last.weights == root.last.weights,
            'changes': int((cases[1] != cases[2]).sum()), 'dirty_changes': int((cases[0] != cases[2]).sum()),
            'dirty_exact': dirty.last.weights == root.last.weights, 'digest': root.last.fingerprint()}
