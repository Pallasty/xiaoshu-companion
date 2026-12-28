"""Single-slot offline C5→C6 trial. No persistent service or runtime registration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from scripts.benchmark_xdm_r4d3d3b import labels, sequences
from scripts.xdm_decisionnet import Array, DecisionNet, Labels
from scripts.xdm_loop_search import Bit, acceptable, states

LAYOUT = (Bit('U', 'C'),)
BUDGET = 400
BATCH = 32


class Strategy(StrEnum):
    SCRATCH = 'scratch_uniform'
    NO_REPLAY = 'inherit_new_only'
    FROZEN = 'new_row_only'
    UNIFORM = 'inherit_uniform'
    PRIORITY = 'inherit_disagreement'


class Phase(StrEnum):
    PROPOSED = 'proposed'
    EXPLORE = 'explore'
    TRIAL = 'trial'
    CONSOLIDATE = 'consolidate'
    READY = 'ready'
    STABLE = 'stable'
    RETIRED = 'retired'


@dataclass(frozen=True)
class Ticket:
    """A single outstanding FIT request. Indices name examples, not externally supplied labels."""

    module: str
    generation: int
    version: int
    indices: tuple[int, ...]


def _encode(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(obj: Any) -> str:
    return hashlib.sha256(_encode(obj)).hexdigest()


def _copy(net: DecisionNet) -> DecisionNet:
    return DecisionNet(*(a.copy() for a in net.parameters))


def expand(base: DecisionNet) -> DecisionNet:
    """Add a silent U input without sharing any mutable storage with the parent."""
    if len(base.w) != 3:
        raise ValueError('expected C5 core')
    candidate = _copy(base)
    candidate.w = np.pad(candidate.w, ((0, 1), (0, 0)))
    return candidate


class Curriculum:
    """One reproducible FIT corpus, stored as old rows followed by new rows."""

    def __init__(self, *, active_only: bool = False) -> None:
        streams = sequences(1, 2, 3)
        old = [s for s in streams if 'U' not in s]
        self.active_only = active_only
        rows = old + [s for s in streams if 'U' in (s.rpartition('C')[2] if active_only else s)]
        self.cut = len(old)
        self.x = states(rows, LAYOUT)
        self.y = labels(rows)
        self.x.flags.writeable = self.y.flags.writeable = False
        self.fingerprint = _digest([rows, self.x.tolist(), self.y.tolist()])

    def baseline(self) -> DecisionNet:
        return DecisionNet.fit(self.x[:self.cut, :3], self.y[:self.cut], np.full((self.cut, 2), np.nan))


class Adam:
    """Stateful equivalent of the original fixed AdamW, with an optional row mask."""

    def __init__(self, net: DecisionNet) -> None:
        self.first = [np.zeros_like(w) for w in net.parameters]
        self.second = [np.zeros_like(w) for w in net.parameters]

    def update(self, net: DecisionNet, x: Array, y: Labels, step: int, frozen: bool) -> None:
        _, gradients = net.loss_grad(x, y, np.full((len(y), 2), np.nan))
        for i, (w, g, m, v) in enumerate(zip(net.parameters, gradients, self.first, self.second, strict=True)):
            if frozen:
                if i:
                    continue
                w, g, m, v = w[-1:], g[-1:], m[-1:], v[-1:]
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g**2
            if w.ndim == 2:
                w *= 1 - .02 * .001
            w -= .02 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)


def _phase(step: int) -> Phase:
    if step < 200:
        return Phase.EXPLORE
    if step < 300:
        return Phase.TRIAL
    return Phase.CONSOLIDATE if step < BUDGET else Phase.READY


class Trial:
    """Isolated proposal; server-side effects and online feedback are deliberately absent."""

    def __init__(self, data: Curriculum, parent: DecisionNet, strategy: Strategy, seed: int,
                 generation: int = 1) -> None:
        if type(generation) is not int or generation < 1 or type(seed) is not int or seed < 0:
            raise ValueError('invalid trial identity')
        self.data = data
        self.strategy = Strategy(strategy)
        self.seed = seed
        self.generation = generation
        self.base = _copy(parent)
        for w in self.base.parameters:
            w.flags.writeable = False
        self.module = _digest([data.fingerprint, [w.tolist() for w in parent.parameters],
                               LAYOUT[0].row(), self.strategy, seed])
        self.candidate = DecisionNet.initialize(4) if self.strategy == Strategy.SCRATCH else expand(parent)
        self.optimizer = Adam(self.candidate)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.version = 0
        self.phase = Phase.PROPOSED
        self.pending: Ticket | None = None
        self._anchor = self.base.predict(data.x[:data.cut, :3])[0]

    @property
    def selected(self) -> DecisionNet:
        return self.candidate if self.phase == Phase.STABLE else self.base

    def _sample(self) -> tuple[int, ...]:
        split = self.data.cut
        n = BATCH if self.strategy == Strategy.NO_REPLAY else BATCH // 2
        batch = self.rng.integers(split, len(self.data.y), size=n).tolist()
        if self.strategy == Strategy.PRIORITY:
            probs, _ = self.candidate.predict(self.data.x[:split])
            delta = np.abs(probs - self._anchor).sum(axis=1)
            batch.extend(np.argsort(-delta, kind='stable')[:BATCH // 4].tolist())
        batch.extend(self.rng.integers(0, split, size=BATCH - len(batch)).tolist())
        return tuple(batch)

    def request(self) -> Ticket:
        if self.phase in (Phase.STABLE, Phase.RETIRED, Phase.READY):
            raise ValueError('no training budget')
        if self.pending is None:
            self.phase = _phase(self.version)
            self.pending = Ticket(self.module, self.generation, self.version, self._sample())
        return self.pending

    def apply(self, ticket: Ticket) -> bool:
        """Reject stale, duplicate or misdirected results without consuming any budget."""
        if self.pending is None or ticket != self.pending or self.phase != _phase(self.version):
            return False
        rows = list(self.pending.indices)
        self.optimizer.update(self.candidate, self.data.x[rows], self.data.y[rows], self.version + 1,
                              self.strategy == Strategy.FROZEN)
        self.pending = None
        self.version += 1
        self.phase = _phase(self.version)
        return True

    def run_to(self, step: int) -> None:
        if type(step) is not int or not self.version <= step <= BUDGET:
            raise ValueError('invalid training target')
        while self.version < step:
            if not self.apply(self.request()):
                raise RuntimeError('unexpected stale ticket')

    def retire(self) -> None:
        if self.phase in (Phase.STABLE, Phase.RETIRED):
            raise ValueError('already decided')
        self.pending = None
        self.phase = Phase.RETIRED

    def successor(self) -> Trial:
        if self.phase != Phase.RETIRED:
            raise ValueError('slot still occupied')
        return Trial(self.data, self.base, self.strategy, self.seed, self.generation + 1)

    def decide(self) -> tuple[int, int]:
        if self.phase != Phase.READY:
            raise ValueError('not ready for calibration')
        cal = sequences(4)
        x = states(cal, LAYOUT)
        truth = labels(cal)
        old = self.base.predict(x[:, :3])[0].argmax(axis=1)
        new = self.candidate.predict(x)[0].argmax(axis=1)
        passed = acceptable(old, new, truth, np.array(['U' not in s for s in cal]))
        self.phase = Phase.STABLE if passed else Phase.RETIRED
        return int((old == truth).sum()), int((new == truth).sum())

    def snapshot(self) -> bytes:
        """Canonical state at an update boundary; FIT is reconstructed and checked by digest."""
        state = {
            'schema': 'xdm-c3-adamw-v1', 'fit': self.data.fingerprint, 'split': self.data.cut,
            'layout': LAYOUT[0].row(), 'budget': BUDGET, 'batch': BATCH,
            'module': self.module, 'generation': self.generation, 'version': self.version,
            'strategy': self.strategy, 'seed': self.seed, 'phase': self.phase,
            'base': [w.tolist() for w in self.base.parameters],
            'candidate': [w.tolist() for w in self.candidate.parameters],
            'first': [m.tolist() for m in self.optimizer.first],
            'second': [v.tolist() for v in self.optimizer.second],
            'rng': self.rng.bit_generator.state,
            'pending': asdict(self.pending) if self.pending else None,
        }
        return _encode({'state': state, 'sha256': _digest(state)})

    @classmethod
    def restore(cls, data: Curriculum, blob: bytes) -> Trial:
        """Validate a trusted local snapshot before making a resumed trial available."""
        try:
            packet = json.loads(blob)
            state = packet['state']
            if _digest(state) != packet['sha256']:
                raise ValueError('checkpoint checksum mismatch')
            parent = DecisionNet.initialize(3)
            _load_arrays(parent.parameters, state['base'])
            trial = cls(data, parent, Strategy(state['strategy']), state['seed'], state['generation'])
            _load_arrays(trial.candidate.parameters, state['candidate'])
            _load_arrays(trial.optimizer.first, state['first'])
            _load_arrays(trial.optimizer.second, state['second'])
            if any((v < 0).any() for v in trial.optimizer.second):
                raise ValueError('negative second moment')
            trial.version = state['version']
            trial.phase = Phase(state['phase'])
            trial.rng.bit_generator.state = state['rng']
            if state['pending'] is not None:
                indices = tuple(state['pending']['indices'])
                trial.pending = Ticket(trial.module, trial.generation, trial.version, indices)
            trial._check_progress()
            # Canonical re-encoding also checks schema, curriculum, module, pending identity and limits.
            if trial.snapshot() != blob:
                raise ValueError('checkpoint configuration or identity mismatch')
            return trial
        except (KeyError, TypeError, OverflowError, IndexError) as exc:
            raise ValueError('invalid checkpoint') from exc

    def _check_progress(self) -> None:
        if type(self.version) is not int or not 0 <= self.version <= BUDGET:
            raise ValueError('invalid update cursor')
        allowed = {_phase(self.version), Phase.RETIRED}
        if self.version == 0:
            allowed.add(Phase.PROPOSED)
        if self.version == BUDGET:
            allowed.add(Phase.STABLE)
        if self.phase not in allowed:
            raise ValueError('invalid checkpoint phase')
        if self.pending is not None:
            indices = self.pending.indices
            fresh = BATCH if self.strategy == Strategy.NO_REPLAY else BATCH // 2
            if (self.phase != _phase(self.version) or self.version >= BUDGET or len(indices) != BATCH
                    or any(type(i) is not int or not 0 <= i < len(self.data.y)
                           or (i >= self.data.cut) != (pos < fresh) for pos, i in enumerate(indices))):
                raise ValueError('invalid pending batch')


def _load_arrays(target: tuple[Array, ...] | list[Array], saved: list[Any]) -> None:
    for array, values in zip(target, saved, strict=True):
        x = np.asarray(values, dtype=np.float64)
        if array.shape != x.shape or not np.isfinite(x).all():
            raise ValueError('invalid tensor')
        array[:] = x
