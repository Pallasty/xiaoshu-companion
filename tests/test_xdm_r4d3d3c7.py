"""C7 evidence scope, decision-changing unknowns, one question and matched diaries."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import pytest

from scripts import benchmark_xdm_r4d3d3c7 as study
from scripts import xdm_history_match as match
from scripts.xdm_premise_audit import audit
from scripts.xdm_premises import (
    ALL, Bits, Inquiry, Observation, Reason, agreement, assess, compatible, question, recommend,
)
from scripts.xdm_residual import Strategy
from scripts.xdm_trail import Attempt, Check, Day

ZERO = (0, 0, 0, 0)
AWAY = (1, 0, 0, 0)
QUIET = (0, 1, 0, 0)


def test_complete_oracle_and_hard_veto() -> None:
    for h, x in product(ALL, repeat=2):
        expected = study.gold(h, x)
        assert recommend(h, x) == expected
        assert assess((h,), x, blocked=False).matches(expected) is True
        assert assess((h,), x, blocked=False).matches(not expected) is False
        assert assess((h,), x, blocked=True).reason == Reason.VETO
    assert assess((), ZERO, blocked=True).expected is False
    assert assess(ALL, ZERO, blocked=None).expected is None


def test_missing_fact_is_not_false_or_necessarily_relevant() -> None:
    partial = (None, 0, 0, 0)
    assert assess((ZERO,), partial, blocked=False).reason == Reason.FACTS
    assert assess((AWAY,), partial, blocked=False).expected is True
    assert assess(ALL, AWAY, blocked=False).reason == Reason.RULE
    ambiguous = assess(ALL, partial, blocked=False)
    assert ambiguous.reason == Reason.BOTH and ambiguous.matches(False) is None
    assert assess((ZERO,), AWAY, blocked=None).expected is False
    with pytest.raises(ValueError):
        assess(ALL, (0, 0, 0), blocked=False)
    with pytest.raises(ValueError):
        ambiguous.matches(None)  # type: ignore[arg-type]


def test_conflicting_evidence_is_quarantined() -> None:
    conflict = (Observation(AWAY, True), Observation(AWAY, False))
    assert compatible(conflict) == ()
    assert agreement((), AWAY) is None
    assert assess((), AWAY, blocked=False).reason == Reason.CONFLICT
    q = Inquiry('one', 2, conflict, (QUIET,))
    with pytest.raises(ValueError):
        q.ask(QUIET)


def test_question_scope_expiry_and_retraction() -> None:
    a, b = (Inquiry('one', 2, (), (AWAY, QUIET)) for _ in range(2))
    ticket = a.ask(AWAY)
    for invalid in (b.ask(AWAY), replace(ticket, source='two'), replace(ticket, revision=3),
                    replace(ticket, case=QUIET)):
        with pytest.raises(ValueError):
            a.reply(invalid, True)
    assert a.space == ALL
    a.reply(ticket, False)
    assert len(a.space) == 8 and agreement(a.space, AWAY) is False
    with pytest.raises(ValueError):
        a.reply(ticket, True)
    a.revoke(ticket)
    assert a.space == ALL and a.revision == 3
    with pytest.raises(ValueError):
        a.revoke(ticket)
    with pytest.raises(ValueError):
        a.ask(QUIET)
    with pytest.raises(ValueError):
        a.reply(ticket, False)


def test_refusing_or_revoking_a_pending_question() -> None:
    for decline in (True, False):
        q = Inquiry('s', 0, (), (AWAY, QUIET))
        t = q.ask(AWAY)
        if decline:
            q.reply(t, None)
        else:
            q.revoke(t)
        assert q.space == ALL and agreement(q.space, AWAY) is None
        with pytest.raises(ValueError):
            q.ask(QUIET)
        with pytest.raises(ValueError):
            q.reply(t, False)


def test_question_selection_and_held_out_boundary() -> None:
    assert question(ALL, (ZERO,), 'split') is None
    assert question(ALL, (ZERO, AWAY), 'split') == AWAY
    assert question(ALL, (ZERO, AWAY), 'coverage') == AWAY
    for x in match.cases('final'):
        with pytest.raises(ValueError):
            Inquiry('s', 1, (), (x,))
        with pytest.raises(ValueError):
            Inquiry('s', 1, (Observation(x, False),), ())
    with pytest.raises(ValueError):
        Inquiry('s', 1, (Observation(AWAY, False),), (AWAY,))
    for method in study.POLICIES:
        with patch.object(study, 'gold', wraps=study.gold) as spy:
            study.prepare(ZERO, (ZERO, AWAY, QUIET), method, 0)
            assert all(sum(c.args[1]) <= 2 for c in spy.call_args_list)
            assert spy.call_count == (3 if method in ('none', 'guess', 'decline') else 4)


def test_question_report_and_adverse_controls() -> None:
    report = study.benchmark()
    assert study.render(report) + '\n' == (study.ROOT / 'questions.json').read_text()
    c = report['counts']
    for row in c.values():
        assert row['determined'] + row['unknown'] == 48 * 7 * 5
        assert row['false_positive'] + row['false_negative'] == row['wrong']
    assert c['none']['determined'] == c['decline']['determined'] == 96 * 7
    assert c['split']['determined'] == 178 * 7 > c['random']['determined']
    assert c['split']['wrong'] == c['coverage']['wrong'] == c['random']['wrong'] == 0
    assert c['guess']['wrong'] == 75 * 7 and c['opposite']['wrong'] == 65 * 7
    assert c['outside']['wrong'] == 34 * 7


def test_history_scope_and_reason_sensitive_choice() -> None:
    ok = Check(42, 42, 0, 0, 0, 1, 1)
    a = Attempt(Strategy.ROW, ok, ok, 0., 100)
    history = Day('task', 1, (a,))
    assert match.advise(history, 'task') == Strategy.ROW
    bad = replace(ok, correct=41, fresh_reads=0)
    for failed, target in [(replace(a, fit=bad), Strategy.THAW), (replace(a, dev=bad), Strategy.EXPERT),
                           (replace(a, fit=replace(bad, missed_reject=1)), Strategy.EXPERT)]:
        assert match.advise(replace(history, attempts=(failed,)), 'task') == target
    with pytest.raises(ValueError):
        match.advise(history, 'other')


def test_identifiability_and_disjoint_new_families() -> None:
    def states(split: str) -> set[Bits]:
        return set(match.cases(split))

    parts = [states(s) for s in ('fit', 'dev', 'final')]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(ALL)
    for world in ALL:
        fit, dev, final = (match.batch(world, s) for s in ('fit', 'dev', 'final'))
        assert match.identifiable(fit, dev)
        assert all(data.x[32:, 5].all() and not data.x[:32, 5].any() for data in (fit, dev, final))
        with pytest.raises(ValueError):
            match.identifiable(fit, final)


def test_history_matching_and_sealed_audit() -> None:
    report = match.benchmark()
    assert study.render(report) + '\n' == (study.ROOT / 'history.json').read_text()
    assert report['known'] == report['n'] == 48
    assert all(group['accepted'] == 0 for group in report['summary'].values())
    assert report['summary']['true']['nominated'] == 7
    assert report['summary']['displaced']['nominated'] == 5
    assert report['pair_vs_true']['displaced']['different'] == 16
    for seed, method in product(match.SEEDS, match.ORDER):
        rows = [r for r in report['trace'] if r['seed'] == seed
                and r['day1']['attempts'][0]['method'] == method]
        correct = [r['routes']['true']['attempt']['method'] for r in rows]
        displaced = [r['routes']['displaced']['attempt']['method'] for r in rows]
        assert displaced == correct[1:] + correct[:1]
    assert all(not r['routes']['true']['nominated'] or r['routes']['true']['audit']['missed_reject']
               for r in report['trace'])


def test_posthoc_information_audit() -> None:
    report = audit()
    assert report == json.loads((study.ROOT / 'audit.json').read_text())
    assert report['fit']['unknown'] == 78 and report['fit_and_dev']['determined'] == 480
    assert sum(report['partial'].values()) == 48 * 3**5
