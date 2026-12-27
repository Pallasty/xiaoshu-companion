"""Single-slot synthetic resource replay on top of the frozen D1 matcher. No I/O."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

from scripts.xdm_r4c3evidence import Evidence, Plan
from scripts.xdm_r4d1 import CATALOG, Estimate, Limits, Match, Path, _index, _valid_limits, match
from server.session_kernel import TurnScope

_QWEN = frozenset(p.key for p in CATALOG if p.backend == "local_qwen4")


class Slot(Enum):
    READY = "qwen_ready"
    LOADING = "qwen_loading"
    EMPTY = "empty"
    RELEASING = "other_releasing"
    BLOCKED = "other_occupied"


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Host forecast, inclusive integer seconds; reserved memory excludes this slot."""

    version: int
    captured_at: int
    valid_through: int
    limits: Limits
    host_free_mib: int
    device_mib: int
    reserved_mib: int
    slot: Slot
    queue_ms: int
    transition_ms: int = 0  # remaining load or already-initiated release, at capture

    def valid(self) -> bool:
        numbers = (self.version, self.captured_at, self.valid_through, self.host_free_mib,
                   self.device_mib, self.reserved_mib, self.queue_ms, self.transition_ms)
        if not all(type(x) is int and x >= 0 for x in numbers):
            return False
        return (self.version > 0 and self.captured_at <= self.valid_through
                and self.reserved_mib <= self.device_mib and type(self.slot) is Slot
                and (self.transition_ms > 0) == (self.slot in (Slot.LOADING, Slot.RELEASING))
                and _valid_limits(self.limits))


@dataclass(frozen=True, slots=True)
class Update:
    """Differences by node/profile binding. Never return withdrawn path details."""

    result: Match
    added: int
    withdrawn: int
    repriced: int


def _project(e: Estimate, snapshot: ResourceSnapshot) -> Estimate:
    if e.key not in _QWEN:
        return e
    # The frozen load estimate is a full cold start. No assumed queue drainage
    # or transition progress without a new host observation.
    load = e.load_ms if snapshot.slot in (Slot.EMPTY, Slot.RELEASING) else 0
    return replace(e, queue_ms=snapshot.queue_ms, load_ms=load + snapshot.transition_ms)


def _filter(base: Match, estimates: dict[str, Estimate], snapshot: ResourceSnapshot, now: int) -> Match:
    """Narrow D1's complete paths only. Forecast expiry is distinct from input expiry."""
    if now > snapshot.valid_through:
        return Match("snapshot_expired")
    if base.error:
        return base
    excluded = set(base.excluded)
    paths = []
    for path in base.paths:
        for _, key in path.bindings:
            peak = estimates[key].peak_mib
            if key in _QWEN:
                if snapshot.slot is Slot.BLOCKED:
                    excluded.add((key, "slot_busy"))
                    break
                if peak > snapshot.device_mib - snapshot.reserved_mib:
                    excluded.add((key, "device_memory"))
                    break
            elif peak > snapshot.host_free_mib:
                excluded.add((key, "host_memory"))
                break
        else:
            if path.total_ms > (snapshot.valid_through - now) * 1000:
                excluded.add((path.bindings[-1][1], "forecast_deadline"))
            else:
                paths.append(path)
    return Match("" if paths else "no_candidate", tuple(paths), tuple(sorted(excluded)))


class Monitor:
    """Single-owner replay. Rebuild every alternative from current inputs on each tick.

    The host reports every change and supplies the same observation instances for
    the life of this plan. Even an unchanged path is advisory, never a reservation.
    """

    def __init__(self, estimates: tuple[Estimate, ...]) -> None:
        self._estimates = _index(estimates)
        self._plan: Plan | None = None
        self._samples: frozenset[Evidence] = frozenset()
        self._snapshot: ResourceSnapshot | None = None
        self._now = -1
        self._paths: tuple[Path, ...] = ()
        self._closed = False

    def _stop(self, reason: str) -> Update:
        self._closed = True
        withdrawn = len(self._paths)
        self._paths = ()
        return Update(Match(reason), 0, withdrawn, 0)

    def observe(self, plan: Plan, scope: TurnScope, samples: tuple[Evidence, ...], now: int,
                snapshot: ResourceSnapshot) -> Update:
        """Apply a current host snapshot, revalidate D1 constraints and report churn."""
        if self._closed:
            return self._stop("closed")
        if type(now) is not int or now < 0 or now < self._now:
            return self._stop("clock")
        if self._estimates is None:
            return self._stop("invalid_estimates")
        if self._plan is not None and self._plan is not plan:
            return self._stop("plan_changed")
        if type(snapshot) is not ResourceSnapshot or not snapshot.valid() or snapshot.captured_at > now:
            return self._stop("invalid_snapshot")
        prior = self._snapshot
        if prior is not None:
            if snapshot.version < prior.version or snapshot.captured_at < prior.captured_at:
                return self._stop("snapshot_rollback")
            if snapshot.version == prior.version and snapshot != prior:
                return self._stop("snapshot_conflict")

        projected = tuple(_project(e, snapshot) for e in self._estimates.values())
        base = match(plan, scope, samples, now, snapshot.limits, projected)
        if base.error not in ("", "no_candidate"):
            return self._stop(base.error)
        # D1 has checked all evidence types, bindings, slot uniqueness and ages.
        current = frozenset(samples)
        if prior is not None and current != self._samples:
            return self._stop("evidence_changed")
        result = _filter(base, self._estimates, snapshot, now)
        before = {p.bindings: p for p in self._paths}
        after = {p.bindings: p for p in result.paths}
        self._plan, self._samples = plan, current
        self._snapshot, self._now, self._paths = snapshot, now, result.paths
        return Update(result, len(after.keys() - before.keys()), len(before.keys() - after.keys()),
                      sum(before[k] != after[k] for k in before.keys() & after.keys()))
