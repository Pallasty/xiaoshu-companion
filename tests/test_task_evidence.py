"""Only the synthetic CPU peak contract; no workstation, SSH, or real queue."""
from types import SimpleNamespace

import pytest

from scripts.task_receipts import Ledger

REF = 'a' * 64
OWNER = SimpleNamespace(member='parent', project='/demo', sid='sample')


@pytest.fixture
def ledger():
    db = Ledger()
    assert db.reserve(OWNER, REF)
    yield db
    db.db.close()


def event(db, role, seq, kind, **extra):
    return db.record(role, dict(db.binding(REF), sequence=seq, event=kind, **extra))


@pytest.mark.parametrize('patch', [dict(run='0'*32), dict(target='different'), dict(task='live'),
                                  dict(ref='b'*64), dict(source='queue'), dict(sequence=True),
                                  dict(event='completed'), dict(verified=True)])
def test_binding_required_before_state_or_duplicate(ledger, patch):
    valid = dict(ledger.binding(REF), sequence=1, event='accepted')
    with pytest.raises(ValueError):
        ledger.record('worker', valid)
    assert ledger.record('queue', valid) == 'recorded'
    with pytest.raises(ValueError):
        ledger.record('queue', valid | patch)
    assert ledger.read(OWNER, REF)['state'] == 'accepted'


def test_normal_exit_needs_independent_evidence(ledger):
    event(ledger, 'queue', 1, 'accepted')
    event(ledger, 'worker', 2, 'started')
    event(ledger, 'worker', 3, 'exited', code=0, peak=27)
    assert ledger.read(OWNER, REF)['state'] == 'awaiting_verification'
    for source in ('worker', 'queue', 'presence', 'windows'):
        with pytest.raises(ValueError):
            event(ledger, source, 4, 'checked', peak=27)
    assert event(ledger, 'verifier', 4, 'checked', peak=27) == 'recorded'
    result = ledger.read(OWNER, REF)
    assert result['state'] == 'completed' and result['verified'] and result['delivery'] == 'not_sent'
    assert event(ledger, 'verifier', 4, 'checked', peak=27) == 'duplicate'
    with pytest.raises(ValueError):
        event(ledger, 'verifier', 4, 'checked', peak=26)
    ledger.db.execute('DELETE FROM evidence WHERE seq=2')
    assert ledger.read(OWNER, REF)['state'] == 'unknown'


@pytest.mark.parametrize('reported,checked', [(26,27), (27,26), (26,26)])
def test_mismatch_or_two_incorrect_claims_cannot_succeed(ledger, reported, checked):
    event(ledger, 'queue', 1, 'accepted')
    event(ledger, 'worker', 2, 'started')
    event(ledger, 'worker', 3, 'exited', code=0, peak=reported)
    event(ledger, 'verifier', 4, 'checked', peak=checked)
    snap = ledger.read(OWNER, REF)
    assert snap['state'] == 'verification_failed' and not snap['verified']
    with pytest.raises(ValueError):
        event(ledger, 'verifier', 5, 'checked', peak=27)


def test_legacy_success_or_missing_evidence_is_not_verified(ledger):
    ledger.db.execute('INSERT INTO simulations VALUES(?,?,?,?)', ('b'*64, ledger.owner(OWNER), 4, 'completed'))
    assert ledger.read(OWNER, 'latest')['state'] == 'unknown'
    ledger.db.execute("UPDATE simulations SET state='completed' WHERE id=?", (REF,))
    assert ledger.read(OWNER, REF)['state'] == 'unknown'


def test_equal_target_does_not_allow_cross_operation_or_cross_run(ledger):
    another = 'b' * 64
    assert ledger.reserve(OWNER, another)
    pkt = dict(ledger.binding(REF), sequence=1, event='accepted')
    with pytest.raises(ValueError):
        ledger.record('queue', pkt | {'ref':another})
    assert ledger.read(OWNER, another)['state'] == 'not_sent'


@pytest.mark.parametrize('extra', [dict(code=True), dict(code=0), dict(code=0, peak=True),
                                   dict(code=0, peak=101), dict(code=1, peak=27)])
def test_incomplete_worker_result_does_not_advance(ledger, extra):
    event(ledger, 'queue', 1, 'accepted')
    event(ledger, 'worker', 2, 'started')
    with pytest.raises(ValueError):
        event(ledger, 'worker', 3, 'exited', **extra)
    assert ledger.read(OWNER, REF)['state'] == 'started'


def test_no_success_from_approval_or_heartbeat(tmp_path):
    from scripts.task_broker import Broker
    broker = Broker(tmp_path, {'/demo'})
    with pytest.raises(ValueError):
        broker.control(dict(op='event', ref=REF, sequence=1, state='completed'))
    with pytest.raises(ValueError):
        broker.dispatch(dict(op='event', ref=REF, event='checked', peak=27))
