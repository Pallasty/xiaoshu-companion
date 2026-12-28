"""Bounded, instance-local factual memory for the C2 offline experiment."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal


@dataclass(frozen=True)
class Key:
    source: str
    entity: str
    role: Literal['request', 'receipt']

    def __post_init__(self) -> None:
        if (not all(type(s) is str and s.strip() for s in (self.source, self.entity))
                or self.role not in ('request', 'receipt')):
            raise ValueError('invalid key')


@dataclass(frozen=True)
class Ref:
    key: Key
    slot: int
    generation: int
    version: int
    ledger: object = field(repr=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.key, Key) or type(self.slot) is not int or self.slot < 0
                or any(type(i) is not int or i < 1 for i in (self.generation, self.version))):
            raise ValueError('invalid reference')


@dataclass(frozen=True)
class Fact:
    ref: Ref
    created: int
    updated: int
    value: int


class Ledger:
    """No persistence, authorization or implicit eviction. Only successful writes advance time."""

    def __init__(self, capacity: int = 2) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError('invalid capacity')
        self._slots: list[Fact | None] = [None] * capacity
        self._generations = [0] * capacity
        self._clock = 0
        self._identity = object()

    def snapshot(self) -> tuple[Fact | None, ...]:
        return tuple(self._slots)

    def read(self, ref: Ref) -> Fact | None:
        if not isinstance(ref, Ref) or ref.ledger is not self._identity or ref.slot >= len(self._slots):
            return None
        fact = self._slots[ref.slot]
        return fact if fact is not None and fact.ref == ref else None

    def _fresh(self, tick: int) -> bool:
        return type(tick) is int and tick > self._clock

    def create(self, key: Key, value: int, tick: int) -> Ref | None:
        if (not isinstance(key, Key) or not self._fresh(tick) or type(value) is not int or value <= 0
                or None not in self._slots or any(f and f.ref.key == key for f in self._slots)):
            return None
        slot = self._slots.index(None)
        ref = Ref(key, slot, self._generations[slot] + 1, 1, self._identity)
        self._generations[slot] = ref.generation
        self._slots[slot] = Fact(ref, tick, tick, value)
        self._clock = tick
        return ref

    def _editable(self, ref: Ref, actor: str, tick: int) -> Fact | None:
        fact = self.read(ref)
        if (fact is None or not self._fresh(tick) or ref.key.role != 'request'
                or type(actor) is not str or actor != ref.key.source):
            return None
        return fact

    def revise(self, ref: Ref, actor: str, value: int, tick: int) -> Ref | None:
        fact = self._editable(ref, actor, tick)
        if fact is None or type(value) is not int or value <= 0:
            return None
        new = replace(ref, version=ref.version + 1)
        self._slots[ref.slot] = replace(fact, ref=new, updated=tick, value=value)
        self._clock = tick
        return new

    def cancel(self, ref: Ref, actor: str, tick: int) -> bool:
        if self._editable(ref, actor, tick) is None:
            return False
        self._slots[ref.slot] = None
        self._clock = tick
        return True
