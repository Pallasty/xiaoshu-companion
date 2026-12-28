"""C4 isolated learning branches. Trusted, local snapshots only; no service hooks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from uuid import uuid4

import numpy as np

from scripts.xdm_decisionnet import ACTIONS, WIDTH, Array, DecisionNet, Labels
from scripts.xdm_lifecycle import BATCH, BUDGET, Adam, Phase, _digest, _encode, _load_arrays, _phase
from scripts.xdm_parent import Pool, calibrate, grow


class Replay(StrEnum):
    NONE = 'none'
    UNIFORM = 'uniform'
    PRIORITY = 'priority'


class Mode(StrEnum):
    FULL = 'full'
    ROW = 'row'
    SCRATCH = 'scratch'


class RowAdam:
    """Only form the last input gradient and its two moments. No auxiliary targets."""

    def __init__(self) -> None:
        self.first = [np.zeros((1, WIDTH))]
        self.second = [np.zeros((1, WIDTH))]

    def update(self, net: DecisionNet, x: Array, y: Labels, step: int) -> None:
        hidden, logs, _, _ = net._forward(x)
        delta = np.exp(logs)
        delta[np.arange(len(x)), y] -= 1
        trunk = ((delta / len(x)) @ net.out[:, :len(ACTIONS)].T) * (1 - hidden**2)
        g = x[:, -1:].T @ trunk
        m, v = self.first[0], self.second[0]
        m *= .9
        m += .1 * g
        v *= .999
        v += .001 * g**2
        net.w[-1:] *= 1 - .02 * .001
        net.w[-1:] -= .02 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)


@dataclass(frozen=True)
class Parent:
    lineage_id: str
    generation: int
    checkpoint: str
    net: DecisionNet

    @classmethod
    def seal(cls, net: DecisionNet, predecessor: Parent | None = None) -> Parent:
        generation = 0 if predecessor is None else predecessor.generation + 1
        if len(net.w) != generation + 3:
            raise ValueError('parent generation mismatch')
        lineage = uuid4().hex if predecessor is None else predecessor.lineage_id
        frozen = DecisionNet(*(w.copy() for w in net.parameters))
        for w in frozen.parameters:
            w.flags.writeable = False
        checkpoint = _digest([lineage, generation, predecessor.checkpoint if predecessor else None,
                              [w.tolist() for w in frozen.parameters]])
        return cls(lineage, generation, checkpoint, frozen)


@dataclass(frozen=True)
class Identity:
    lineage_id: str
    branch_id: str
    parent_checkpoint: str
    generation: int


@dataclass(frozen=True)
class Feedback:
    identity: Identity
    parameter_version: int
    indices: tuple[int, ...]


class Branch:
    """One pending FIT request per branch. A failed fork keeps its exact parent."""

    def __init__(self, parent: Parent, pool: Pool, mode: Mode, replay: Replay, seed: int) -> None:
        self.parent = self.selected = parent
        self.pool = pool
        self.mode, self.replay = Mode(mode), Replay(replay)
        width = len(parent.net.w) + 1
        if (pool.length or width not in (4, 5) or pool.x.shape != (len(pool.y), width)
                or type(seed) is not int or seed < 0
                or (self.mode == Mode.SCRATCH and self.replay != Replay.UNIFORM)):
            raise ValueError('invalid branch configuration')
        self.identity = Identity(parent.lineage_id, uuid4().hex, parent.checkpoint, parent.generation + 1)
        self.seed = seed
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.candidate = DecisionNet.initialize(width) if mode == Mode.SCRATCH else grow(parent.net)
        self.optimizer = RowAdam() if mode == Mode.ROW else Adam(self.candidate)
        self.anchor = (parent.net.predict(pool.x[:pool.cut, :-1])[0]
                       if replay == Replay.PRIORITY else None)
        self.version = 0
        self.phase = Phase.PROPOSED
        self.pending: Feedback | None = None

    @property
    def fresh(self) -> int:
        return BATCH if self.replay == Replay.NONE else BATCH // 2

    def request(self) -> Feedback:
        if self.phase in (Phase.RETIRED, Phase.READY, Phase.STABLE):
            raise ValueError('branch closed')
        if self.pending is None:
            self.phase = _phase(self.version)
            cut = self.pool.cut
            rows = self.rng.integers(cut, len(self.pool.y), size=self.fresh).tolist()
            if self.anchor is not None:
                current = self.candidate.predict(self.pool.x[:cut])[0]
                shift = np.abs(current - self.anchor).sum(axis=1)
                rows.extend(np.argsort(-shift, kind='stable')[:BATCH // 4].tolist())
            rows.extend(self.rng.integers(0, cut, size=BATCH - len(rows)).tolist())
            self.pending = Feedback(self.identity, self.version, tuple(rows))
        return self.pending

    def apply(self, feedback: Feedback) -> bool:
        if self.pending is None or feedback != self.pending or self.phase != _phase(self.version):
            return False
        indices = list(self.pending.indices)
        x, y = self.pool.x[indices], self.pool.y[indices]
        if isinstance(self.optimizer, RowAdam):
            self.optimizer.update(self.candidate, x, y, self.version + 1)
        else:
            self.optimizer.update(self.candidate, x, y, self.version + 1, False)
        self.pending = None
        self.version += 1
        self.phase = _phase(self.version)
        return True

    def run_to(self, step: int = BUDGET) -> None:
        if type(step) is not int or not self.version <= step <= BUDGET:
            raise ValueError('invalid target')
        while self.version < step:
            if not self.apply(self.request()):
                raise RuntimeError('lost local batch')

    def retire(self) -> None:
        if self.phase in (Phase.STABLE, Phase.RETIRED):
            raise ValueError('already decided')
        self.pending = None
        self.phase = Phase.RETIRED

    def decide(self) -> tuple[int, int, bool]:
        if self.phase != Phase.READY:
            raise ValueError('not ready')
        result = calibrate(self.parent.net, self.candidate)
        if result[2]:
            self.selected = Parent.seal(self.candidate, self.parent)
            self.phase = Phase.STABLE
        else:
            self.retire()
        return result

    def snapshot(self) -> bytes:
        """Reference an immutable parent, persist mutable state including prefetched rows."""
        state = {
            'schema': 'xdm-c4-v1', 'identity': asdict(self.identity), 'seed': self.seed,
            'pool': _digest([self.pool.cut, self.pool.x.tolist(), self.pool.y.tolist()]),
            'mode': self.mode, 'replay': self.replay, 'budget': BUDGET, 'batch': BATCH,
            'version': self.version, 'phase': self.phase, 'selected': self.selected.checkpoint,
            'net': [w.tolist() for w in self.candidate.parameters],
            'first': [w.tolist() for w in self.optimizer.first],
            'second': [w.tolist() for w in self.optimizer.second], 'rng': self.rng.bit_generator.state,
            'pending': asdict(self.pending) if self.pending else None,
        }
        return _encode({'state': state, 'sha256': _digest(state)})

    @classmethod
    def restore(cls, parent: Parent, pool: Pool, expected: Identity, blob: bytes) -> Branch:
        """Resume the *same* trusted branch, never issue an independent fork by restore."""
        try:
            packet = json.loads(blob)
            s = packet['state']
            if packet['sha256'] != _digest(s) or s['identity'] != asdict(expected):
                raise ValueError('wrong branch or damaged checkpoint')
            t = cls(parent, pool, Mode(s['mode']), Replay(s['replay']), s['seed'])
            t.identity = Identity(parent.lineage_id, expected.branch_id, parent.checkpoint, parent.generation + 1)
            t.version, t.phase = s['version'], Phase(s['phase'])
            if type(t.version) is not int or not 0 <= t.version <= BUDGET:
                raise ValueError('invalid version')
            allowed = {_phase(t.version), Phase.RETIRED}
            if t.version == 0:
                allowed.add(Phase.PROPOSED)
            if t.version == BUDGET:
                allowed.add(Phase.STABLE)
            if t.phase not in allowed:
                raise ValueError('phase mismatch')
            _load_arrays(t.candidate.parameters, s['net'])
            _load_arrays(t.optimizer.first, s['first'])
            _load_arrays(t.optimizer.second, s['second'])
            if any((v < 0).any() for v in t.optimizer.second):
                raise ValueError('invalid moments')
            t.rng.bit_generator.state = s['rng']
            if t.phase == Phase.STABLE:
                t.selected = Parent.seal(t.candidate, parent)
            if s['pending'] is not None:
                rows = tuple(s['pending']['indices'])
                if (t.phase != _phase(t.version) or t.version >= BUDGET or len(rows) != BATCH
                        or any(type(i) is not int or not 0 <= i < len(pool.y)
                               or (i >= pool.cut) != (pos < t.fresh) for pos, i in enumerate(rows))):
                    raise ValueError('invalid pending rows')
                t.pending = Feedback(t.identity, t.version, rows)
            if t.snapshot() != blob:
                raise ValueError('parent or configuration mismatch')
            return t
        except (TypeError, KeyError, OverflowError, IndexError) as exc:
            raise ValueError('malformed branch snapshot') from exc
