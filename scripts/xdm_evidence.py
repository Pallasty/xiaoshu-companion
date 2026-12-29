"""C8 trusted, in-process bitemporal evidence ledger. No real data or persistence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from scripts.xdm_premises import Observation


class Role(StrEnum):
    TRAIN = 'trainer'
    RULE = 'interpreter'
    MANAGE = 'manager'


READERS = frozenset(Role)
MIN_TRUST = 80


@dataclass(frozen=True, order=True)
class Key:
    subject: str
    source: str
    name: str

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v.strip() for v in (self.subject, self.source, self.name)):
            raise ValueError('missing evidence identity')


@dataclass(frozen=True)
class Ref:
    ledger: str
    key: Key
    revision: int


@dataclass(frozen=True)
class Entry:
    ref: Ref
    observed: int
    start: int
    until: int | None
    readers: frozenset[Role]
    trust: int
    value: Observation | str | None
    parents: tuple[Ref, ...]


@dataclass(frozen=True)
class View:
    subject: str
    role: Role
    at: int
    known: int
    entries: tuple[Entry, ...]

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(e.value for e in self.entries if isinstance(e.value, Observation))

    @property
    def refs(self) -> tuple[Ref, ...]:
        return tuple(e.ref for e in self.entries)


def _tick(value: int) -> bool:
    return type(value) is int and value >= 0


class Ledger:
    """Append-only local clock; queries evaluate dependencies at both specified times."""

    def __init__(self) -> None:
        self._id = uuid4().hex
        self._clock = 0
        self._spent: set[Ref] = set()
        self._log: dict[Key, list[Entry]] = {}

    @property
    def now(self) -> int:
        return self._clock

    def _effective(self, key: Key, at: int, known: int) -> Entry | None:
        # Select a revision BEFORE checking expiry, trust, audience or revocation.
        return next((e for e in reversed(self._log.get(key, []))
                     if e.observed <= known and e.start <= at), None)

    def get(self, key: Key, role: Role, *, at: int, known: int) -> Entry | None:
        if not _tick(at) or not _tick(known) or known > self.now or not isinstance(role, Role):
            raise ValueError('invalid time or role')
        pending: list[tuple[Key, Ref | None]] = [(key, None)]
        seen: set[Ref] = set()
        root = None
        while pending:
            item, expected = pending.pop()
            e = self._effective(item, at, known)
            if (e is None or (expected is not None and e.ref != expected) or role not in e.readers
                    or e.trust < MIN_TRUST or e.value is None or (e.until is not None and at >= e.until)):
                return None
            if root is None:
                root = e
            if e.ref not in seen:
                seen.add(e.ref)
                pending.extend((p.key, p) for p in e.parents)
        return root

    def _latest(self, key: Key, previous: Ref | None, observed: int) -> int:
        if not _tick(observed) or observed <= self.now:
            raise ValueError('observation clock must advance')
        rows = self._log.get(key, [])
        if (rows[-1].ref if rows else None) != previous:
            raise ValueError('stale or foreign revision')
        return len(rows) + 1

    def put(self, key: Key, value: Observation | str, *, observed: int, start: int,
            previous: Ref | None = None, until: int | None = None, readers: frozenset[Role] = READERS,
            trust: int = 100, parents: tuple[Ref, ...] = ()) -> Ref:
        revision = self._latest(key, previous, observed)
        readers = frozenset(readers)
        parents = tuple(parents)
        if (not _tick(start) or (until is not None and (not _tick(until) or until <= start))
                or not readers or not all(isinstance(r, Role) for r in readers)
                or type(trust) is not int or not 0 <= trust <= 100):
            raise ValueError('invalid evidence attributes')
        if isinstance(value, Observation):
            if parents or not isinstance(value.case, tuple):
                raise ValueError('expected a primary observation')
        elif not isinstance(value, str) or not value or not parents:
            raise ValueError('derived entries require a name and dependencies')
        for ref in parents:
            if ref.key.subject != key.subject or ref.key == key:
                raise ValueError('cross-subject or self dependency')
            for role in readers:
                entry = self.get(ref.key, role, at=start, known=self.now)
                if entry is None or entry.ref != ref:
                    raise ValueError('invisible, expired or stale dependency')
        ref = Ref(self._id, key, revision)
        self._log.setdefault(key, []).append(Entry(ref, observed, start, until, readers, trust, value, parents))
        self._clock = observed
        return ref

    def revoke(self, previous: Ref, *, observed: int) -> Ref:
        """Retract even past validity at the new knowledge cutoff; old views remain replayable."""
        key = previous.key
        revision = self._latest(key, previous, observed)
        if self._log[key][-1].value is None:
            raise ValueError('already revoked')
        ref = Ref(self._id, key, revision)
        self._log[key].append(Entry(ref, observed, 0, None, READERS, 0, None, ()))
        self._clock = observed
        return ref

    def view(self, subject: str, role: Role, *, at: int, known: int) -> View:
        """Capture all visible primary labels, not just the ones used last time."""
        if not _tick(at) or not _tick(known) or known > self.now or not isinstance(role, Role):
            raise ValueError('invalid time or role')
        entries = []
        for key in sorted(self._log):
            if key.subject == subject:
                e = self.get(key, role, at=at, known=known)
                if e is not None and isinstance(e.value, Observation):
                    entries.append(e)
        return View(subject, role, at, known, tuple(entries))

    def aligned(self, subject: str, *, at: int, known: int) -> View:
        train = self.view(subject, Role.TRAIN, at=at, known=known)
        rules = self.view(subject, Role.RULE, at=at, known=known)
        if train.refs != rules.refs:
            raise ValueError('different visible evidence')
        return train

    def require_current(self, snapshot: View, *, at: int) -> None:
        if (snapshot.role != Role.TRAIN or at < snapshot.at or not snapshot.entries
                or self.aligned(snapshot.subject, at=at, known=self.now).entries != snapshot.entries):
            raise ValueError('stale training snapshot')

    def claim(self, snapshot: View, candidate: Ref, *, at: int) -> None:
        """One local evaluation per candidate revision, with the original primary set."""
        self.require_current(snapshot, at=at)
        entry = self.get(candidate.key, Role.TRAIN, at=at, known=self.now)
        if (candidate in self._spent or candidate.key.subject != snapshot.subject or entry is None
                or entry.ref != candidate or entry.value != 'candidate'):
            raise ValueError('candidate unavailable')
        pending = list(entry.parents)
        seen: set[Ref] = set()
        inputs: set[Ref] = set()
        while pending:
            ref = pending.pop()
            if ref in seen:
                continue
            seen.add(ref)
            parent = self._log[ref.key][ref.revision - 1]  # checked by get above
            if isinstance(parent.value, Observation):
                inputs.add(ref)
            pending.extend(parent.parents)
        if inputs != set(snapshot.refs):
            raise ValueError('candidate trained on different evidence')
        self._spent.add(candidate)
