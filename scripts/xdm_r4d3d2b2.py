"""Development-only output contracts and paired counterfactual accounting. No I/O."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

from scripts.xdm_r4d3d1 import CELLS, EFFORTS, _decode

FAMILY_ON = frozenset({"extraction", "condition", "math"})
BUDGET_ON = frozenset({"extraction", "condition"})
POLICIES = ("always_off", "always_on", "family", "budget", "contract_first", "oracle")


def _fields(value: Any, /, **schema: type) -> bool:
    return (type(value) is dict and value.keys() == schema.keys()
            and all(type(value[k]) is kind for k, kind in schema.items()))


def conforms(family: str, text: str) -> bool:
    """Check the public development schema only. No target, judge or on response."""
    try:
        value = _decode(text, 16_384)
    except ValueError:
        return False
    if family == "condition":
        return type(value) is bool
    if family == "math":
        return type(value) in (int, Decimal)
    if family == "structure":
        return _fields(value, **{"from": int, "to": int})
    if family == "tool":
        return (_fields(value, action=str, site=str, ticket=str)
                and value["action"] in ("stock", "history", "reject"))
    if family == "evidence":
        return (_fields(value, source=str, value=int) and value["source"] in ("x", "y", "z")) or (
            _fields(value, reject=bool) and value["reject"] is True
        )
    if family in ("extraction", "plan"):
        if type(value) is not list or not all(type(s) is str for s in value) or len(set(value)) != len(value):
            return False
        if family == "plan":
            return not value or set(value) == set("ABCDE")
        return set(value) <= {"P1", "P2", "P3", "P4", "P5", "P6"}
    if family == "dag":
        return _fields(value, nodes=list, edges=list, output=str) and all(
            type(item) is list and len(item) == 3 and all(type(s) is str for s in item)
            for field in ("nodes", "edges") for item in value[field]
        )
    raise ValueError("unknown development family")


def select(policy: str, family: str, off_conforms: bool) -> tuple[str, ...]:
    """Return calls to charge, last call wins. Oracle deliberately unavailable here."""
    if policy == "contract_first":
        return ("off",) if off_conforms else ("off", "on")
    use_on = {"always_off": False, "always_on": True, "family": family in FAMILY_ON,
              "budget": family in BUDGET_ON}
    if policy not in use_on:
        raise ValueError("unknown deployable baseline")
    return ("on",) if use_on[policy] else ("off",)


def _oracle(row: dict[str, Any]) -> tuple[str, ...]:
    # Stable tie break: off precedes on. This reference alone sees both labels and costs.
    return (max(EFFORTS, key=lambda e: (row[e]["correct"], -row[e]["latency_ms"])),)


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare on one common denominator. Missing output counts are not zeros."""
    paired = [row for row in rows if row["cell"] != "unavailable"]
    result = {}
    for policy in POLICIES:
        costs = []
        correct = gains = losses = on = 0
        for row in paired:
            calls = (_oracle(row) if policy == "oracle" else
                     select(policy, row["family"], row["off"]["conforms"]))
            costs.extend(row[e] for e in calls)
            selected = row[calls[-1]]["correct"]
            correct += selected
            on += calls[-1] == "on"
            gains += selected and not row["off"]["correct"]
            losses += not selected and row["off"]["correct"]
        tokens = [a["completion_tokens"] for a in costs if a["completion_tokens"] is not None]
        result[policy] = {
            "n": len(paired), "correct": correct, "on": on, "requests": len(costs),
            "gains_vs_off": gains, "losses_vs_off": losses,
            "latency_ms": sum(a["latency_ms"] for a in costs) if costs else None,
            "token_records": len(tokens), "completion_tokens": sum(tokens) if tokens else None,
        }
    return result


def breakdown(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["cell"] for row in rows)
    return {key: counts[key] for key in (*CELLS.values(), "unavailable")}
