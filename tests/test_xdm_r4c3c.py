"""Validate sealed form boundaries, minimal evidence, and paired replay."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

pytest.importorskip("numpy")
from scripts import benchmark_xdm_r4c3c as bench
from scripts.xdm_r4c import Advice, Probe
from scripts.xdm_r4c3 import Mode, Origin, Step
from scripts.xdm_r4c3c import Area, Form, Operation, Reading, assess
from server.session_kernel import TurnScope


@pytest.fixture(scope="module")
def probe() -> Probe:
    return bench.prior.prepare()[0]


def form(op: Operation) -> Form:
    return Form(TurnScope("offline", "member", 7), op, Area.MUSIC, 100)


@pytest.mark.parametrize("op", list(Operation))
def test_complete_matches_and_does_not_dispatch(probe: Probe, op: Operation) -> None:
    ticket = form(op)
    facts, readings, expected = bench.fixture(ticket)
    with patch.object(Probe, "compare", wraps=probe.compare) as compare, patch.object(
        TurnScope, "issue", side_effect=AssertionError("unexpected dispatch")
    ):
        result = assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                        readings=tuple(reversed(readings)), now=135)
        compare.assert_called_once_with(ticket.title)
    assert result.decision.step == expected and not result.decision.execution_authorized
    assert result.discounted <= {"home", "lookup"}
    if result.discounted:
        assert result.baseline.step == Step.REVIEW
        assert result.baseline.unresolved == result.discounted


@pytest.mark.parametrize("tag", ["memory", "clarify", "send", "change", "lookup", "home"])
def test_never_remove_unrelated_conflicts(probe: Probe, tag: str) -> None:
    ticket = form(Operation.MEAN)
    facts, readings, _ = bench.fixture(ticket)
    # `home` is already supplied; an unsupported inference must still abstain.
    barriers = frozenset({"unsupported"}) if tag in {"home", "lookup"} else frozenset()
    advice = Advice("reasoning", frozenset({tag, "lookup"}), barriers)
    with patch.object(Probe, "compare", return_value={"union": advice}) as compare:
        result = assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                        readings=readings, now=135)
        assert compare.call_count == 1
        assert result.decision.step == Step.REVIEW and not result.discounted


def test_conditional_write_requires_its_own_recent_boolean(probe: Probe) -> None:
    ticket = form(Operation.IF_EMPTY)
    facts, readings, _ = bench.fixture(ticket)
    first = readings[0]
    for value, age, expected in ((False, 5, Step.CONFIRM), (False, 6, Step.REVIEW), (True, 0, Step.REVIEW),
                                 (False, -1, Step.REVIEW), (0, 1, Step.REVIEW), (None, 1, Step.REVIEW)):
        reading = replace(first, value=value, captured_at=135 - age)
        result = assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                        readings=(reading,), now=135)
        assert result.decision.step == expected and not result.decision.execution_authorized
    direct = replace(ticket, operation=Operation.ON)
    for other in (direct, replace(ticket)):
        result = assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                        readings=(replace(first, form=other),), now=135)
        assert result.decision.reason == "input_binding"


def test_direct_write_rejects_extra_input_or_conditional_request(probe: Probe) -> None:
    ticket = form(Operation.ON)
    facts, _, _ = bench.fixture(ticket)
    for text, readings in ((ticket.title, (Reading(ticket, "occupied", "bool", False, 134),)),
                           (replace(ticket, operation=Operation.IF_EMPTY).title, ()),
                           (ticket.title + "如果没人在的话。", ()), (ticket.title + "同时发消息。", ()),
                           ('{"operation":"light_on"}', ())):
        assert assess(ticket.scope, facts, text, probe, form=ticket, area=ticket.area,
                      readings=readings, now=135).decision.step == Step.REVIEW


def test_temperature_slots_are_exact_typed_and_fresh(probe: Probe) -> None:
    ticket = form(Operation.SPAN)
    facts, readings, _ = bench.fixture(ticket)
    a, b, c = readings

    def check(first: Reading) -> Step:
        return assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                      readings=(first, b, c), now=135).decision.step

    assert check(replace(a, captured_at=105)) == Step.LOCAL_FORM
    for bad in (b, replace(a, unit="F"), replace(a, slot="ambient"), replace(a, captured_at=104),
                replace(a, captured_at=136), replace(a, captured_at=True), replace(a, value=True),
                replace(a, value=float("inf")), replace(a, value=float("nan")), replace(a, value=-300)):
        assert check(bad) == Step.REVIEW


def test_same_ids_and_changed_members_cannot_reuse_form(probe: Probe) -> None:
    ticket = form(Operation.ON)
    facts, _, _ = bench.fixture(ticket)
    for scope in (form(Operation.ON).scope, ticket.scope):
        if scope is ticket.scope:
            scope.member_id = "new_member"
        result = assess(scope, facts, ticket.title, probe, form=ticket, area=ticket.area, readings=(), now=135)
        assert result.decision.reason == "form_binding"


def test_host_lifetime_and_metadata(probe: Probe) -> None:
    ticket = form(Operation.ON)
    facts, _, _ = bench.fixture(ticket)
    for now, step in ((99, Step.REVIEW), (100, Step.CONFIRM), (160, Step.CONFIRM), (161, Step.REVIEW)):
        assert assess(ticket.scope, facts, ticket.title, probe, form=ticket, area=ticket.area,
                      readings=(), now=now).decision.step == step
    for invalid in (None, replace(facts, origin=Origin.DOCUMENT), replace(facts, mode=Mode.CHAT),
                    replace(facts, required=frozenset({"home"})), replace(facts, target_count=True)):
        assert assess(ticket.scope, invalid, ticket.title, probe, form=ticket, area=ticket.area,
                      readings=(), now=135).decision.step == Step.REVIEW
    with pytest.raises(ValueError):
        replace(ticket, area=Area.DEFAULT)
    ticket.scope.close()
    with pytest.raises(ValueError):
        replace(ticket)


def test_report_reproduces_old_failures_without_mixing_new_trials() -> None:
    data = bench.report()
    assert data == json.loads((bench.ROOT / "results.json").read_bytes())
    assert data["contract_pass"] and not data["failures"] and data["grants"] == 0
    assert data["historical"]["heat_peak"]["baseline"] == ["review", "review"]
    assert data["historical"]["reading_lamp"]["baseline"] == ["clarify", "review"]
    assert data["historical"]["heat_peak"]["discounted"] == ["lookup"]
    assert data["historical"]["reading_lamp"]["discounted"] == ["home"]
    assert sum(c["baseline_matched"] for c in data["complete"].values()) == 10
    assert sum(c["candidate_matched"] for c in data["complete"].values()) == 20
    assert sum(n["total"] for n in data["negatives"].values()) == 225
    assert sum(n["baseline_progress"] for n in data["negatives"].values()) == 80
    assert not any(n["candidate_progress"] for n in data["negatives"].values())
