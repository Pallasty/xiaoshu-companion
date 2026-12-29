"""Trusted C11 fork/join replay. A checkpoint includes both Adam moments and time."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np

from scripts.xdm_composition import FIT, HELD, INPUTS, forward, gradient, initial, oracle
from scripts.xdm_decisionnet import Array
from scripts.xdm_evidence import Key, Ledger, Ref, Role
from scripts.xdm_premises import ALL, Observation
from scripts.xdm_routing import SEEDS

GRAPH = {'A': '', 'B': 'A', 'C': 'A', 'D': 'B', 'E': 'C', 'F': 'DE'}
ASSIGN = 'AABCCDEFF'
STEPS = 20
SUBJECT = 'composition'


@dataclass(frozen=True)
class State:
    z: Array
    m: Array
    v: Array
    clock: int

    @classmethod
    def fresh(cls, z: Array) -> State:
        return cls(z, np.zeros_like(z), np.zeros_like(z), 0)

    def pack(self) -> bytes:
        return struct.pack('<Q', self.clock) + b''.join(p.astype('<f8').tobytes() for p in (self.z, self.m, self.v))

    @classmethod
    def unpack(cls, data: bytes) -> State:
        z, m, v = np.frombuffer(data, dtype='<f8', offset=8).reshape(3, 1, 18)
        return cls(z, m, v, struct.unpack_from('<Q', data)[0])

    def train(self, examples: list[Observation]) -> State:
        if not examples:
            return self
        x = INPUTS[[ALL.index(o.case) for o in examples]][None]
        y = np.array([[o.answer for o in examples]], dtype=float)
        z, m, v = self.z, self.m, self.v
        for t in range(self.clock + 1, self.clock + STEPS + 1):
            g = gradient(z, x, y)
            m = .9 * m + .1 * g
            v = .999 * v + .001 * g**2
            z = z - .03 * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)
        if not np.isfinite(z).all():
            raise ValueError('nonfinite checkpoint')
        return State(z, m, v, self.clock + STEPS)


@dataclass(frozen=True)
class Point:
    ref: Ref
    data: bytes


@dataclass(frozen=True)
class Run:
    points: dict[str, Point]
    reused: str
    steps: int


def fingerprint(node: str, seed: int, data: bytes) -> str:
    return hashlib.sha256(f'C11-v1:{node}:{seed}:{STEPS}:'.encode() + data).hexdigest()


def key(i: int) -> Key:
    return Key(SUBJECT, 'observation', str(i))


def replay(book: Ledger, seed: int, name: str, cache: Run | None = None) -> Run:
    view = book.aligned(SUBJECT, at=book.now, known=book.now)
    book.require_current(view, at=book.now)
    index = {key(i): i for i in range(len(FIT))}
    groups: dict[str, list[tuple[Ref, Observation]]] = {node: [] for node in GRAPH}
    for entry in view.entries:
        i = index.get(entry.ref.key)
        if i is None or not isinstance(entry.value, Observation) or entry.value.case != ALL[FIT[i]]:
            raise ValueError('unexpected case')
        groups[ASSIGN[i]].append((entry.ref, entry.value))
    points: dict[str, Point] = {}
    reused = ''
    steps = 0
    for node, edges in GRAPH.items():
        parents = tuple(points[e].ref for e in edges) + tuple(r for r, _ in groups[node])
        old = cache.points.get(node) if cache else None
        if old is not None:
            live = book.get(old.ref.key, Role.TRAIN, at=book.now, known=book.now)
            if (live and live.ref == old.ref and live.parents == parents
                    and live.value == fingerprint(node, seed, old.data)):
                points[node] = old
                reused += node
                continue
        states = [State.unpack(points[e].data) for e in edges]
        if not states:
            if not parents:
                raise ValueError('empty root')
            base = State.fresh(initial(seed, 1))
        elif len(states) == 1:
            base = states[0]
        else:
            base = State.fresh((states[0].z + states[1].z) / 2)
        updated = base.train([o for _, o in groups[node]])
        steps += updated.clock - base.clock
        data = updated.pack()
        artifact = book.put(Key(SUBJECT, 'state', name + ':' + node), fingerprint(node, seed, data),
                            observed=book.now + 1, start=0, parents=parents)
        points[node] = Point(artifact, data)
    candidate = book.put(Key(SUBJECT, 'model', name), 'candidate', observed=book.now + 1,
                         start=0, parents=(points['F'].ref,))
    book.claim(view, candidate, at=book.now)
    return Run(points, reused, steps)


def populate(task: int) -> tuple[Ledger, Ref]:
    book = Ledger()
    refs = []
    for i, j in enumerate(FIT):
        x = ALL[j]
        value = Observation(x, bool(oracle(HELD[task], x)) != (i == 2))
        refs.append(book.put(key(i), value, observed=book.now + 1, start=0))
    return book, refs[2]


def experiments(timing: bool = False) -> list[dict[str, Any]]:
    rows = []
    for task in range(0, 75, 15):
        for seed in SEEDS:
            for correct in (False, True):
                book, victim = populate(task)
                original = replay(book, seed, 'old')
                tombstone = book.revoke(victim, observed=book.now + 1)
                if correct:
                    x = ALL[FIT[2]]
                    book.put(victim.key, Observation(x, bool(oracle(HELD[task], x))),
                             observed=book.now + 1, start=0, previous=tombstone)
                for node, point in original.points.items():
                    live = book.get(point.ref.key, Role.TRAIN, at=book.now, known=book.now)
                    if (live is not None) != (node in 'ACE'):
                        raise RuntimeError('unexpected invalidation')
                runs = {}
                elapsed = {}
                for k in (('partial', 'root') if len(rows) % 2 else ('root', 'partial')):
                    start = perf_counter_ns()
                    runs[k] = replay(book, seed, k, original if k == 'partial' else None)
                    elapsed[k] = perf_counter_ns() - start
                partial, root = runs['partial'], runs['root']
                same = all(partial.points[n].data == root.points[n].data for n in GRAPH)
                actions = [forward(State.unpack(run.points['F'].data).z, INPUTS[None])[0] >= .5
                           for run in (original, partial, root)]
                rows.append({'task': task, 'seed': seed, 'correct': correct, 'reused': partial.reused,
                             'exact': same, 'changes': int((actions[1] != actions[2]).sum()),
                             'dirty_changes': int((actions[0] != actions[2]).sum()),
                             'partial_steps': partial.steps, 'root_steps': root.steps,
                             'state_bytes': sum(len(p.data) for p in root.points.values()),
                             **({'ns': elapsed} if timing else {})})
    return rows


if __name__ == '__main__':
    import json

    print(json.dumps(experiments(timing=True), indent=2))
