"""Deterministic, I/O-free replay of host dispatch interleavings."""

from itertools import product

from server.session_kernel import CallState, TurnScope


def test_close_preserves_completed_and_separates_unsent_from_unknown() -> None:
    turn = TurnScope("s", "child", 1)
    assert not turn.issue("  ")
    for key in ("waiting", "sent", "done", "lost"):
        assert turn.issue(key)
        if key != "waiting":
            assert turn.claim(key)
    assert turn.settle("done", confirmed=True)
    assert turn.settle("lost", confirmed=False)
    assert not turn.issue("lost")
    assert not turn.settle("lost", confirmed=True)
    turn.close()
    turn.close()
    assert not turn.claim("waiting")
    assert not turn.settle("sent", confirmed=True)
    assert turn.state("waiting") == CallState.CANCELLED
    assert turn.state("sent") == turn.state("lost") == CallState.UNKNOWN
    assert turn.state("done") == CallState.COMPLETED
    assert not turn.issue("new")


def test_replay_all_short_event_sequences() -> None:
    # Five events cover issue → claim → settle → cancel → late result, and
    # every permutation with repetitions (including close before dispatch).
    for events in product(("issue", "claim", "finish", "lost", "close"), repeat=5):
        turn = TurnScope("s", "child", 1)
        accepted: list[str] = []
        for event in events:
            before = turn.state("x")
            was_open = turn.active
            if event == "close":
                turn.close()
                assert not turn.active
                assert turn.state("x") not in (CallState.ISSUED, CallState.CLAIMED)
                continue
            if event == "issue":
                ok = turn.issue("x")
            elif event == "claim":
                ok = turn.claim("x")
            else:
                ok = turn.settle("x", confirmed=event == "finish")
            if ok:
                assert was_open, events
                accepted.append(event)
                assert accepted in (["issue"], ["issue", "claim"], ["issue", "claim", "finish"],
                                    ["issue", "claim", "lost"]), events
            else:
                assert turn.state("x") == before, events
