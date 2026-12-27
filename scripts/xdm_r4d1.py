"""Read-only, synthetic matching for the closed C3 temperature graphs. No dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from scripts.xdm_r4c3dag import Goal, Kind, validate
from scripts.xdm_r4c3evidence import Event, Evidence, Plan, Replay
from server.session_kernel import TurnScope
from server.xacr import CAPABILITIES, Policy, recommend


class Interface(Enum):
    """Operation as well as I/O shape: equal units do not make reducers interchangeable."""

    SPAN = "span(C,C,C)->C"
    MEAN = "mean(C,C,C)->C"
    ADVICE = "advice(C)->text"
    DECISION = "classify(text)->label"


@dataclass(frozen=True, slots=True)
class Profile:
    backend: str
    effort: str
    interface: Interface
    remote: bool = False
    research_only: bool = False

    @property
    def key(self) -> str:
        return f"{self.backend}:{self.effort}" if self.effort else self.backend


# Host-owned descriptors, not credentials or service discovery. No caller-supplied profiles.
CATALOG = (
    Profile("span", "", Interface.SPAN),
    Profile("mean", "", Interface.MEAN),
    Profile("ridge", "", Interface.DECISION),
    Profile("qwen4_shallow", "", Interface.DECISION),
    Profile("muse_glimmer_1_5_30b_iq3_xxs", "", Interface.ADVICE, research_only=True),
    *(Profile(name, effort, Interface.ADVICE, remote=cap.remote)
      for name, cap in CAPABILITIES.items() for effort in cap.efforts or ("",)),
)
_KEYS = frozenset(p.key for p in CATALOG)
_REQUIRED = {Kind.SPAN: Interface.SPAN, Kind.MEAN: Interface.MEAN, Kind.LOCAL_ADVICE: Interface.ADVICE}


@dataclass(frozen=True, slots=True)
class Estimate:
    """One synthetic configuration. Missing estimates cannot become zero-cost options."""

    key: str
    queue_ms: int
    load_ms: int
    compute_ms: int
    verify_ms: int
    peak_mib: int
    cost_units: int
    context_tokens: int

    @property
    def total_ms(self) -> int:
        return self.queue_ms + self.load_ms + self.compute_ms + self.verify_ms


@dataclass(frozen=True, slots=True)
class Limits:
    policy: Policy
    memory_mib: int
    cost_units: int
    required_tokens: int  # input plus output reserve for the advice node
    margin_ms: int


@dataclass(frozen=True, slots=True)
class Path:
    bindings: tuple[tuple[str, str], ...]  # (node, profile key), in dependency order
    total_ms: int  # includes the host margin once
    peak_mib: int
    cost_units: int


@dataclass(frozen=True, slots=True)
class Match:
    error: str
    paths: tuple[Path, ...] = ()
    excluded: tuple[tuple[str, str], ...] = ()  # profile key and first blocker
    execution_authorized: bool = field(default=False, init=False)


def _natural(*values: int) -> bool:
    return all(type(v) is int and v >= 0 for v in values)


def _valid_limits(limits: Limits) -> bool:
    if type(limits) is not Limits or type(limits.policy) is not Policy:
        return False
    p = limits.policy
    return (type(p.backend) is str and p.backend in {"auto", *CAPABILITIES}
            and all(type(flag) is bool for flag in (p.hybrid, p.budget_available, p.desktop_allowed, p.guest,
                                                  p.private, p.vision_consent, p.lookup_allowed, p.fast_enabled))
            and type(p.unavailable) is frozenset
            and all(type(name) is str for name in p.unavailable)
            and _natural(limits.memory_mib, limits.cost_units, limits.required_tokens, limits.margin_ms))


def _index(estimates: tuple[Estimate, ...]) -> dict[str, Estimate] | None:
    if type(estimates) is not tuple or len(estimates) > len(_KEYS):
        return None
    costs = {}
    for e in estimates:
        if (type(e) is not Estimate or type(e.key) is not str or e.key not in _KEYS or e.key in costs
                or not _natural(e.queue_ms, e.load_ms, e.compute_ms, e.verify_ms,
                                e.peak_mib, e.cost_units, e.context_tokens)):
            return None
        costs[e.key] = e
    return costs


def _blocked(profile: Profile, policy: Policy, allowed_model: str) -> str:
    if profile.research_only:
        return "research_only"
    if profile.remote:
        return "local_only"
    if profile.backend in policy.unavailable:
        return "unavailable"
    if profile.interface is Interface.ADVICE:
        if policy.backend not in ("auto", profile.backend):
            return "manual_lock"
        if profile.backend != allowed_model:
            return "host_policy"
    return ""


def _extend(prefix: Path, node: str, profile: Profile, e: Estimate, limits: Limits,
            remaining_ms: int) -> Path | str:
    """Only serial compute nodes are supported; estimates include all resident memory."""
    total = prefix.total_ms + e.total_ms
    peak = max(prefix.peak_mib, e.peak_mib)
    cost = prefix.cost_units + e.cost_units
    if profile.interface is Interface.ADVICE and e.context_tokens < limits.required_tokens:
        return "context"
    if peak > limits.memory_mib:
        return "memory"
    if cost > limits.cost_units:
        return "cost"
    if total > remaining_ms:
        return "deadline"
    return Path((*prefix.bindings, (node, profile.key)), total, peak, cost)


def match(plan: Plan, scope: TurnScope, samples: tuple[Evidence, ...], now: int,
          limits: Limits, estimates: tuple[Estimate, ...]) -> Match:
    """Enumerate complete serial alternatives, not a ranking, reservation or approval.

    Each call is a fresh snapshot. No prompt, reading, member or confirmation is
    passed to the policy or included in the result. Never reuse as an execution plan.
    """
    if type(plan) is not Plan or type(plan.version) is not int or plan.version < 1:
        return Match("invalid_plan")
    static = validate(plan.graph, plan.host, scope)
    if not static.valid:
        return Match(static.error)
    if plan.host.goal is Goal.DEVICE:
        return Match("host_only")  # Do not even create a confirmation request.
    if not _valid_limits(limits):
        return Match("invalid_limits")
    costs = _index(estimates)
    if costs is None:
        return Match("invalid_estimates")

    # Re-derive from current samples, never trust a caller's value or deadline.
    replay = Replay()
    for event in (Event.START, Event.FINISH):
        outcome = replay.advance(event, plan, scope, samples, now)
        if outcome.error:
            return Match(outcome.error)
    if outcome.result is None:
        return Match("missing_result")
    remaining_ms = (outcome.result.valid_through - now) * 1000
    policy = limits.policy
    # The household inputs are already present. Mark them private without asking
    # XACR for another home lookup. Use its backend restriction, not its effort.
    allowed = recommend("", replace(policy, private=True)).backend if plan.host.goal is Goal.ADVICE else ""
    nodes = {node.name: node.kind for node in plan.graph.nodes}
    paths = [Path((), limits.margin_ms, 0, 0)]
    excluded = []
    for name in (name for layer in static.layers for name in layer if nodes[name] is not Kind.INPUT):
        required = _REQUIRED.get(nodes[name])
        if required is None:
            return Match("host_only")
        extensions = []
        for profile in CATALOG:
            if profile.interface is not required:
                continue
            reason = _blocked(profile, policy, allowed)
            e = costs.get(profile.key)
            if reason or e is None:
                excluded.append((profile.key, reason or "unmeasured"))
                continue
            for prefix in paths:
                result = _extend(prefix, name, profile, e, limits, remaining_ms)
                if isinstance(result, str):
                    excluded.append((profile.key, result))
                else:
                    extensions.append(result)
        if not extensions:
            return Match("no_candidate", excluded=tuple(sorted(excluded)))
        paths = extensions
    return Match("", tuple(sorted(paths, key=lambda p: p.bindings)), tuple(sorted(excluded)))
