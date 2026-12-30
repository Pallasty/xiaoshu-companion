"""No production grants, sessions, messages or project data."""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from scripts.verify_task_boundary import seed, SID, OTHER


@pytest.fixture
def gate(tmp_path):
    from scripts.task_broker import Broker
    from server.task_broker import credentials, fingerprint
    seed(tmp_path)
    broker = Broker(tmp_path, {'/demo', '/demo-private'})
    auth = credentials('dad', 'fixture-parent-token', broker.generation)
    proposal = dict(op='approve', member='dad', project='/demo', sid=SID,
                    rights=['tasks', 'sessions', 'history', 'simulate'], ttl=30,
                    reference=fingerprint(auth['proof'], broker.generation))
    assert 'fixture-parent-token' not in str(auth)
    return broker, auth, proposal


def test_socket_cannot_grant_or_use_reference(gate):
    broker, auth, allow = gate
    with pytest.raises(ValueError):
        broker.dispatch({'op':'sessions', **auth})
    with pytest.raises(ValueError):
        broker.dispatch({**allow, **auth})
    broker.control(allow)
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='sessions', member='dad', proof=allow['reference']))
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='sessions', **dict(auth, member='mom')))
    assert [r['id'] for r in broker.dispatch(dict(op='sessions', **auth))] == [SID]
    assert len(broker.dispatch(dict(op='tasks', limit=10, **auth))['recent_sessions']) == 2
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='history', sid=OTHER, before=0, **auth))


def test_minimal_rights_and_expiry(gate, monkeypatch):
    import scripts.task_broker as module
    broker, auth, allow = gate
    now = [100]
    monkeypatch.setattr(module, 'clock', lambda: now[0])
    broker.control(dict(allow, rights=['sessions']))
    assert not broker.dispatch(dict(op='sessions', **auth))[0]['can_rehearse']
    for op in [dict(op='tasks', limit=1), dict(op='history', sid=SID, before=0),
               dict(op='prepare', sid=SID, text='fixture', ref='a'*64)]:
        with pytest.raises(ValueError):
            broker.dispatch(dict(op, **auth))
    now[0] += 30
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='sessions', **auth))
    with pytest.raises(ValueError):
        broker.control(allow)


def test_inflight_page_cannot_outlive_revoke(gate, monkeypatch):
    broker, auth, allow = gate
    broker.control(allow)
    entered, release = threading.Event(), threading.Event()
    from server.freehand_sessions import FreehandSessions
    original = FreehandSessions.history

    def pause(*args):
        result = original(*args)
        entered.set()
        assert release.wait(4)
        return result

    monkeypatch.setattr(FreehandSessions, 'history', pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(broker.dispatch, dict(op='history', sid=SID, before=0, **auth))
        assert entered.wait(3)
        broker.control(dict(op='revoke', reference=allow['reference']))
        release.set()
        with pytest.raises(ValueError):
            future.result()
    with pytest.raises(ValueError):
        broker.control(allow)


def test_revocation_blocks_pending_message(gate):
    broker, auth, allow = gate
    broker.control(allow)
    item = dict(sid=SID, text='fixture', ref='c'*64, **auth)
    assert broker.dispatch(dict(item, op='prepare')) == 'prepared'
    assert broker.dispatch(dict(auth, op='revoke')) == 'revoked'
    with pytest.raises(ValueError):
        broker.dispatch(dict(item, op='simulate'))
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='history', sid=SID, before=1, **auth))


@pytest.mark.parametrize('patch', [dict(project='/other'), dict(rights=['send']), dict(ttl=True),
                                   dict(ttl=46), dict(sid='../bad'), dict(extra='anything')])
def test_invalid_local_decision(gate, patch):
    broker, _, allow = gate
    with pytest.raises(ValueError):
        broker.control(dict(allow, **patch))


def test_generation_and_session_are_not_transferable(gate):
    broker, auth, allow = gate
    broker.control(allow)
    broker.generation = 'different'
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='sessions', **auth))


def test_concurrent_submit_consumes_only_once(gate):
    broker, auth, allow = gate
    broker.control(allow)
    item = dict(sid=SID, text='fixture', ref='b'*64, **auth)
    assert broker.dispatch(dict(item, op='prepare')) == 'prepared'
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda _: broker.dispatch(dict(item, op='simulate')), range(2)))
    assert sorted(replies) == ['rejected', 'simulated']


def test_old_pending_not_usable_by_different_grant(gate):
    from server.task_broker import credentials, fingerprint
    broker, auth, allow = gate
    broker.control(allow)
    other = credentials('dad', 'second', broker.generation)
    broker.control(dict(allow, reference=fingerprint(other['proof'], broker.generation)))
    item = dict(sid=SID, text='fixture', ref='b'*64)
    assert broker.dispatch(dict(item, op='prepare', **auth)) == 'prepared'
    assert broker.dispatch(dict(item, op='simulate', **other)) == 'rejected'
    assert broker.dispatch(dict(item, op='simulate', **auth)) == 'simulated'


def test_channel_timeout_requires_restart(gate, monkeypatch):
    broker, auth, allow = gate
    broker.control(allow)
    monkeypatch.setattr(broker.authority, 'clock', lambda: broker.authority.until)
    with pytest.raises(ValueError):
        broker.dispatch(dict(auth, op='sessions'))
    with pytest.raises(ValueError):
        broker.control({'op': 'pulse'})


@pytest.mark.parametrize('end', ['failed', 'cancelled', 'completed'])
def test_reconcile_after_restart(tmp_path, gate, end):
    from scripts.task_receipts import Ledger
    from dataclasses import replace
    broker, auth, allow = gate
    broker.control(allow)
    grant = broker.authority.entries[allow['reference']]
    ref = 'e'*64
    db = Ledger(tmp_path / 'events.db')
    assert db.reserve(grant, ref)
    assert db.record('queue', dict(db.binding(ref), sequence=1, event='accepted')) == 'recorded'
    db.db.close()
    db = Ledger(tmp_path / 'events.db')
    assert not db.reserve(grant, ref)
    assert db.record('queue', dict(db.binding(ref), sequence=1, event='accepted')) == 'duplicate'
    with pytest.raises(ValueError):
        db.record('worker', dict(db.binding(ref), sequence=3, event='completed'))
    db.record('worker', dict(db.binding(ref), sequence=2, event='started'))
    packet = dict(db.binding(ref), sequence=3)
    if end == 'completed':
        db.record('worker', dict(packet, event='exited', code=0, peak=27))
        db.record('verifier', dict(db.binding(ref), sequence=4, event='checked', peak=27))
    elif end == 'failed':
        db.record('worker', dict(packet, event='exited', code=1))
    else:
        db.record('worker', dict(packet, event='cancelled'))
    with pytest.raises(ValueError):
        db.record('worker', dict(db.binding(ref), sequence=4, event='started'))
    assert db.read(grant, ref)['state'] == end
    assert db.read(replace(grant, member='other'), ref)['state'] == 'unknown'
    db.db.close()


def test_latest_is_scoped_and_late_events_do_not_reorder(gate, tmp_path):
    from scripts.task_receipts import Ledger
    from dataclasses import replace
    broker, auth, allow = gate
    broker.control(allow)
    grant = broker.authority.entries[allow['reference']]
    ledger = Ledger(tmp_path / 'receipts.db')
    broker.ledger = ledger
    first, last = '1' * 64, '2' * 64
    assert ledger.read(grant, 'latest')['empty'] is True
    assert ledger.reserve(grant, first) and ledger.reserve(grant, last)
    ledger.record('queue', dict(ledger.binding(first), sequence=1, event='accepted'))
    for change in (dict(member='mom'), dict(project='/other'), dict(sid=OTHER)):
        other = replace(grant, **change)
        assert ledger.read(other, 'latest')['state'] == 'unknown'
        assert ledger.read(other, last)['state'] == 'unknown'
    snap = broker.dispatch(dict(op='receipt', sid=SID, ref='latest', **auth))
    assert snap['operation'] == last and snap['state'] == 'not_sent'
    assert ledger.read(grant, first)['state'] == 'accepted'
    assert ledger.read(grant, '3' * 64)['state'] == 'unknown'
    ledger.db.close()
