"""Synthetic opt-in phone updates. No actual credentials or household sources."""
from pathlib import Path

import pytest

from scripts.progress_window import ProgressBroker
from scripts.task_broker import Broker
from scripts.verify_task_boundary import seed, SID, OTHER
from server.freehand_sessions import FreehandSessions
from server.progress_client import ProgressClient
from server.task_broker import credentials, fingerprint


@pytest.fixture
def phone(tmp_path, monkeypatch):
    now = [0]
    monkeypatch.setattr('scripts.task_broker.clock', lambda: now[0])
    seed(tmp_path)
    broker = ProgressBroker(tmp_path, {'/demo', '/demo-private'})
    auth = credentials('dad', 'fixture-phone', broker.generation)
    data = dict(op='progress', sid=SID, selection='a'*64, **auth)
    watch = dict(op='watch', reference=fingerprint(auth['proof'], broker.generation), member='dad',
                 project='/demo', sid=SID, seconds=300, selection=data['selection'])
    return broker, now, data, watch


def test_no_implicit_watch_or_ordinary_extension(phone, tmp_path):
    broker, _, data, watch = phone
    with pytest.raises(ValueError):
        Broker(tmp_path, {'/demo'}).control(watch)
    with pytest.raises(ValueError):
        broker.dispatch(data)
    with pytest.raises(ValueError):
        broker.dispatch(dict(watch, proof=data['proof']))
    normal = dict(op='approve', reference=watch['reference'], member='dad', project='/demo',
                  sid=SID, rights=['sessions'], ttl=46)
    with pytest.raises(ValueError):
        broker.control(normal)
    with pytest.raises(ValueError):
        broker.control(dict(normal, rights=['simulate'], ttl=20))
    broker.control(dict(normal, ttl=45))
    with pytest.raises(ValueError):
        broker.control(watch)


@pytest.mark.parametrize('change', [dict(seconds=301), dict(seconds=True), dict(seconds=0),
                                    dict(selection=None), dict(project='/demo-private'), dict(rights=['history'])])
def test_window_scope(phone, change):
    broker, _, _, watch = phone
    with pytest.raises(ValueError):
        broker.control(dict(watch, **change))


def test_no_body_no_list_no_reassignment(phone, monkeypatch):
    broker, _, data, watch = phone
    monkeypatch.setattr(FreehandSessions, 'history', lambda *args: pytest.fail('history opened'))
    assert broker.control(watch) == 'watching'
    auth = {k: data[k] for k in ('proof', 'member')}
    for request in [dict(data, member='mom'), dict(data, sid=OTHER), dict(data, selection='b'*64),
                    dict(data, proof='0'*64), dict(data, extra=True), dict(auth, op='sessions'),
                    dict(auth, op='info', sid=SID), dict(auth, op='history', sid=SID, before=0),
                    dict(auth, op='tasks', limit=1), dict(auth, op='simulate', sid=SID)]:
        with pytest.raises(ValueError):
            broker.dispatch(request)
    assert set(broker.dispatch(data)) == {'updated', 'activity'}


def test_pulse_does_not_renew_deadline(phone):
    broker, now, data, watch = phone
    broker.control(watch)
    for now[0] in range(10, 300, 10):
        broker.control({'op': 'pulse'})
    now[0] = 299
    assert broker.dispatch(data)['activity'] == 'unknown'
    now[0] = 300
    with pytest.raises(ValueError):
        broker.dispatch(data)
    with pytest.raises(ValueError):
        broker.control(watch)


def test_disconnect_and_late_pulse(phone):
    broker, now, data, watch = phone
    broker.control(watch)
    now[0] = 20
    for send, packet in [(broker.control, {'op': 'pulse'}), (broker.dispatch, data)]:
        with pytest.raises(ValueError):
            send(packet)


def test_revoke_while_reading(phone, monkeypatch):
    broker, _, data, watch = phone
    broker.control(watch)
    original = FreehandSessions.session_info

    def revoked(reader, sid):
        result = original(reader, sid)
        assert broker.dispatch(dict(op='revoke', member='dad', proof=data['proof'])) == 'revoked'
        return result

    monkeypatch.setattr(FreehandSessions, 'session_info', revoked)
    with pytest.raises(ValueError):
        broker.dispatch(data)
    with pytest.raises(ValueError):
        broker.control(watch)


def test_replacement_is_not_progress(phone, tmp_path):
    broker, _, data, watch = phone
    broker.control(watch)
    source = tmp_path/'sessions'/SID/'log'/'journal.jsonl'
    source.rename(source.with_suffix('.old'))
    source.touch()
    with pytest.raises(ValueError):
        broker.dispatch(data)


def test_reselect_same_task_requires_new_consent(phone, monkeypatch):
    broker, _, data, watch = phone
    monkeypatch.setattr('server.task_broker.endpoint', lambda view: Path('/run/test.sock'))
    client = ProgressClient()
    assert client.selection('dad') is None
    info = dict(id=SID, updated=1)
    client.focus.set('dad', info)
    selection = client.selection('dad')
    assert selection == client.selection('dad')
    broker.control(dict(watch, selection=selection))
    assert broker.dispatch(dict(data, selection=selection))
    client.focus.clear('dad')
    client.focus.set('dad', info)
    with pytest.raises(ValueError):
        broker.dispatch(dict(data, selection=client.selection('dad')))
