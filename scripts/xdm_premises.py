"""C7 offline advice. Unknown observations, a negative answer and a veto are distinct."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from typing import TypeAlias
from uuid import uuid4

Bits: TypeAlias = tuple[int, ...]
Partial: TypeAlias = tuple[int | None, ...]
Space: TypeAlias = tuple[Bits, ...]
ALL: Space = tuple(product((0, 1), repeat=4))


def recommend(rule: Bits, case: Bits) -> bool:
    away, quiet, urgent, group = case
    remote, sound, override, shared = rule
    return bool((not group or shared) and ((not away or remote) and (not quiet or sound)
                                          or urgent and override))


@dataclass(frozen=True)
class Observation:
    case: Bits
    answer: bool

    def __post_init__(self) -> None:
        if self.case not in ALL or type(self.answer) is not bool:
            raise ValueError('expected complete case and explicit boolean')


def compatible(evidence: tuple[Observation, ...]) -> Space:
    return tuple(h for h in ALL if all(recommend(h, e.case) == e.answer for e in evidence))


class Reason(StrEnum):
    VETO = 'veto'
    CONFLICT = 'conflict'
    FACTS = 'missing_facts'
    RULE = 'unsettled_rule'
    BOTH = 'facts_and_rule'
    KNOWN = 'determined'


@dataclass(frozen=True)
class Finding:
    reason: Reason
    expected: bool | None

    def matches(self, proposed: bool) -> bool | None:
        if type(proposed) is not bool:
            raise ValueError('expected boolean proposal')
        return None if self.expected is None else self.expected == proposed


def assess(space: Space, case: Partial, *, blocked: bool | None) -> Finding:
    """Test each axis for a decision-changing witness, holding the other fixed."""
    if len(case) != 4 or any(x not in (0, 1, None) for x in case):
        raise ValueError('invalid partial case')
    if blocked is not None and type(blocked) is not bool:
        raise ValueError('invalid veto flag')
    if blocked is True:
        return Finding(Reason.VETO, False)
    if not space:
        return Finding(Reason.CONFLICT, None)
    completions = [x for x in ALL if all(v is None or v == w for v, w in zip(case, x, strict=True))]
    predictions = [[recommend(h, x) for x in completions] for h in space]
    if blocked is None:
        for row in predictions:
            row.append(False)
    facts = any(len(set(row)) > 1 for row in predictions)
    rules = any(len(set(column)) > 1 for column in zip(*predictions, strict=True))
    if facts or rules:
        reason = Reason.BOTH if facts and rules else (Reason.FACTS if facts else Reason.RULE)
        return Finding(reason, None)
    return Finding(Reason.KNOWN, predictions[0][0])


def votes(space: Space, case: Bits) -> int:
    return sum(recommend(h, case) for h in space)


def agreement(space: Space, case: Bits) -> bool | None:
    if not space:
        return None
    n = votes(space, case)
    return n == len(space) if n in (0, len(space)) else None


def question(space: Space, pool: Space, policy: str) -> Bits | None:
    """Use only unlabelled probes. Coverage minimizes expected unresolved probe count."""
    if policy not in ('split', 'coverage'):
        raise ValueError('unknown question policy')
    choices = sorted(x for x in pool if 0 < votes(space, x) < len(space))

    def rank(x: Bits) -> int:
        if policy == 'split':
            yes = votes(space, x)
            return -yes * (len(space) - yes)
        cost = 0
        for answer in (False, True):
            subset = tuple(h for h in space if recommend(h, x) == answer)
            cost += len(subset) * sum(agreement(subset, other) is None for other in pool)
        return cost

    return min(choices, key=rank, default=None)


@dataclass(frozen=True)
class Ticket:
    nonce: str
    source: str
    revision: int
    case: Bits


class Inquiry:
    """One synthetic clarification per local encounter, even on refusal or retraction."""

    def __init__(self, source: str, revision: int, evidence: tuple[Observation, ...], pool: Space) -> None:
        if not source or type(revision) is not int or revision < 0:
            raise ValueError('invalid scope')
        if (len(set(pool)) != len(pool) or any(x not in ALL or sum(x) > 2 for x in pool)
                or any(e.case in pool or sum(e.case) > 2 for e in evidence)):
            raise ValueError('invalid evidence/probe boundary')
        self.source = source
        self.revision = revision
        self._initial = evidence
        self._pool = pool
        self._ticket: Ticket | None = None
        self._closed = False
        self._reply: Observation | None = None

    @property
    def space(self) -> Space:
        return compatible(self._initial + ((self._reply,) if self._reply else ()))

    def ask(self, case: Bits) -> Ticket:
        if self._closed or self._ticket is not None or case not in self._pool or not self.space:
            raise ValueError('question not allowed')
        self._ticket = Ticket(uuid4().hex, self.source, self.revision, case)
        return self._ticket

    def reply(self, ticket: Ticket, answer: bool | None) -> None:
        if self._closed or self._ticket is None or ticket != self._ticket:
            raise ValueError('wrong or expired question')
        if answer is not None:
            self._reply = Observation(ticket.case, answer)
        self._closed = True

    def revoke(self, ticket: Ticket) -> None:
        if self._ticket is None or ticket != self._ticket or self.revision != ticket.revision:
            raise ValueError('stale revocation')
        self._closed = True
        self._reply = None
        self.revision += 1
