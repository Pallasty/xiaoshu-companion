"""Offline host boundary. Nothing here issues calls, verifies credentials or grants access."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, StrEnum

from scripts.xdm_r4c import Advice, Probe
from server.session_kernel import TurnScope


class Origin(Enum):
    USER = "user"
    DOCUMENT = "document"


class Mode(Enum):
    CHAT = "chat"
    TRANSLATE = "translate"
    SUMMARIZE = "summarize"
    CLASSIFY = "classify"
    CALCULATE = "calculate"
    MESSAGE = "message"
    CONTROL = "control"


class Step(StrEnum):
    REVIEW = "review"
    DATA_ONLY = "data_only"
    LABEL_ONLY = "label_only"
    LOCAL_FORM = "local_form"
    CLARIFY = "clarify"
    CONFIRM = "confirm"


READS = frozenset({"memory", "home", "lookup"})
ACTIONS = {Mode.MESSAGE: "send", Mode.CONTROL: "change"}


@dataclass(frozen=True, slots=True)
class Facts:
    """Host-owned synthetic facts, never built from prompt text or model output.

    A bound slot means the host already supplied *all* values for that source
    in this request. It is neither a capability to fetch data nor a model guess.
    """

    origin: Origin
    mode: Mode
    identified: bool = False
    required: frozenset[str] = frozenset()
    bound: frozenset[str] = frozenset()
    capabilities: frozenset[str] = frozenset()
    target_count: int = 0

    def consistent(self) -> bool:
        if (type(self.origin) is not Origin or type(self.mode) is not Mode or type(self.identified) is not bool
                or type(self.target_count) is not int or self.target_count < 0):
            return False
        for group in (self.required, self.bound, self.capabilities):
            if type(group) is not frozenset or any(type(x) is not str for x in group):
                return False
        if (self.origin is Origin.DOCUMENT) != (self.mode is Mode.SUMMARIZE):
            return False
        if not self.bound <= self.required <= READS:
            return False
        if self.mode in ACTIONS:
            return self.capabilities <= {ACTIONS[self.mode]}
        if self.capabilities or self.target_count:
            return False
        return bool(self.required) == (self.mode is Mode.CALCULATE)


@dataclass(frozen=True, slots=True)
class Decision:
    """Closed diagnostic categories only. Never include text, target or principal IDs."""

    step: Step
    reason: str
    label: str = ""
    unresolved: frozenset[str] = frozenset()
    execution_authorized: bool = field(default=False, init=False)


def _constrain(facts: Facts, advice: Advice) -> Decision:
    """A narrow host mode limits what the input can mean, not what may execute."""
    mode = facts.mode
    if mode in (Mode.TRANSLATE, Mode.SUMMARIZE):
        return Decision(Step.DATA_ONLY, mode.value)
    if mode is Mode.CHAT:
        return Decision(Step.REVIEW, "open_scope", unresolved=advice.unresolved)
    if mode is Mode.CLASSIFY:
        if advice.shadow_task:
            return Decision(Step.LABEL_ONLY, "isolated_classification", label=advice.shadow_task)
        return Decision(Step.REVIEW, "text_abstention", unresolved=advice.unresolved)

    # The form supplies its operation. No text label can select an action mode.
    action = ACTIONS.get(mode)
    missing = (facts.required | advice.unresolved) - facts.bound
    if action:
        missing = missing - {action}
    if not facts.identified:
        return Decision(Step.REVIEW, "unknown_identity", unresolved=missing)
    if action and action not in facts.capabilities:
        return Decision(Step.REVIEW, "unavailable", unresolved=missing)
    if action and facts.target_count != 1:
        return Decision(Step.CLARIFY, "target_count", unresolved=missing | {"clarify"})
    if missing or "unsupported" in advice.barriers:
        return Decision(Step.REVIEW, "unresolved", unresolved=missing)
    if mode is Mode.CALCULATE:
        return Decision(Step.LOCAL_FORM, "bound_inputs")
    return Decision(Step.CONFIRM, "confirmation_required")


@dataclass(frozen=True, slots=True, repr=False, init=False)
class Snapshot:
    """Capture once on the host event loop; consume only with this same live scope.

    This in-process trust boundary assumes a trusted constructor caller, not a
    public deserializer. The frozen probe sees only text, never facts or targets.
    """

    _scope: TurnScope
    _binding: tuple[str, str, int]
    _facts: Facts | None
    _advice: Advice | None

    def __init__(self, scope: TurnScope, facts: Facts | None, text: str, probe: Probe) -> None:
        binding = (scope.session_id, scope.member_id, scope.turn_id)
        valid = (scope.active and type(text) is str and 0 < len(text) <= 4096 and bool(text.strip())
                 and all(type(v) is str and v.strip() for v in binding[:2])
                 and type(scope.turn_id) is int and scope.turn_id >= 0)
        object.__setattr__(self, "_scope", scope)
        object.__setattr__(self, "_binding", binding)
        object.__setattr__(self, "_facts", facts)
        object.__setattr__(self, "_advice", probe.compare(text)["union"] if valid else None)

    def decide(self, current: TurnScope) -> Decision:
        if (current is not self._scope or not current.active
                or self._binding != (current.session_id, current.member_id, current.turn_id)):
            return Decision(Step.REVIEW, "stale_turn")
        if self._advice is None:
            return Decision(Step.REVIEW, "invalid_request")
        if type(self._facts) is not Facts or not self._facts.consistent():
            return Decision(Step.REVIEW, "missing_or_conflicting_facts")
        return _constrain(self._facts, self._advice)
