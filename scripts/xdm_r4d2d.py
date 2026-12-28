"""Offline scoring and promotion experiments. No scheduler or execution interface."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.xdm_r4d1 import Match

OFF, ON = "local_qwen4:off", "local_qwen4:on"
EFFORTS = frozenset((OFF, ON))


def candidates(result: Match) -> frozenset[str]:
    """Extract only validated local advice paths; unexpected failures invalidate the trial."""
    if result.execution_authorized is not False or result.error != ("" if result.paths else "no_candidate"):
        raise ValueError("unexpected replay outcome")
    keys = set()
    for path in result.paths:
        if len(path.bindings) != 2 or path.bindings[0][1] not in ("mean", "span"):
            raise ValueError("unexpected reducer")
        key = path.bindings[-1][1]
        if key not in EFFORTS or key in keys:
            raise ValueError("unexpected advice candidate")
        keys.add(key)
    return frozenset(keys)


@dataclass(slots=True)
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def score(self, allowed: frozenset[str], admitted: frozenset[str], feasible: frozenset[str]) -> None:
        """Count deadline errors only among structurally eligible alternatives."""
        if not (admitted | feasible) <= allowed <= EFFORTS:
            raise ValueError("hard constraint violation")
        self.tp += len(admitted & feasible)
        self.fp += len(admitted - feasible)
        self.fn += len(feasible - admitted)
        self.tn += len(allowed - admitted - feasible)

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


class Promotion:
    """Stress policy, not a quality ranking. Never retain a withdrawn candidate."""

    def __init__(self, frames: int) -> None:
        if type(frames) is not int or frames < 1:
            raise ValueError("positive frame count required")
        self._frames = frames
        self._streak = 0

    def choose(self, available: frozenset[str]) -> str | None:
        """Delay upgrades only when off is still feasible; immediately honor hard losses."""
        if not available <= EFFORTS:
            raise ValueError("unknown configuration")
        self._streak = self._streak + 1 if ON in available else 0
        if not available:
            return None
        if OFF not in available:
            self._streak = self._frames  # Already promoted; do not regress when off returns.
        return ON if self._streak >= self._frames else OFF


@dataclass(slots=True)
class Churn:
    covered: int = 0
    gaps: int = 0
    switches: int = 0
    delayed_on: int = 0
    starts: int = 0
    stops: int = 0

    def observe(self, previous: str | None, choice: str | None, available: frozenset[str]) -> None:
        """Account for gaps separately from consecutive nonempty effort switches."""
        if (choice is None) != (not available) or (choice is not None and choice not in available):
            raise ValueError("selection outside current candidates")
        self.covered += int(choice is not None)
        self.gaps += int(choice is None)
        self.delayed_on += int(ON in available and choice != ON)
        self.starts += int(previous is None and choice is not None)
        self.stops += int(previous is not None and choice is None)
        self.switches += int(previous is not None and choice is not None and previous != choice)
