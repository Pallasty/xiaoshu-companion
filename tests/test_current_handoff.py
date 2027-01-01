"""Only an explicit suggestion from the linked device. All tasks and tokens are fixtures."""
import pytest

from scripts import desktop_companion as native
from scripts.progress_share import ShareBroker
from scripts.verify_task_boundary import seed, SID, OTHER
from server.freehand_sessions import FreehandSessions
from server.task_broker import credentials, fingerprint


@pytest.fixture
def setup(tmp_path, monkeypatch):
    seed(tmp_path)
    now = [100.0]
    monkeypatch.setattr(native, 'clock', lambda: now[0])
    monkeypatch.setattr(native, 'time', type('Awake', (), {'monotonic':lambda:now[0]}))
    monkeypatch.setattr('scripts.task_broker.clock', lambda:now[0])
    broker = ShareBroker(tmp_path, {'/demo','/demo-private'})
    auth = credentials('dad','fixture',broker.generation)
    key = fingerprint(auth['proof'], broker.generation)
    packet = dict(auth, op='suggest', sid=SID)
    choices = (native.Choice('one','/demo-private',OTHER),native.Choice('two','/demo',SID))
    return broker, key, packet, choices, now


def test_hint_is_not_a_selection_or_permission(setup, monkeypatch):
    b, key, packet, choices, _ = setup
    a = native.Assistant(b.control, 'dad', key, choices, current=True)
    with pytest.raises(ValueError):
        b.dispatch(packet)
    assert a.tick()['state'] == 'choose'
    with monkeypatch.context() as m:
        m.setattr(FreehandSessions,'session_info',lambda *_: pytest.fail('source opened before confirmation'))
        assert b.dispatch(packet) == 'queued'
        with pytest.raises(ValueError):
            b.dispatch(dict(packet, sid=OTHER))
        assert a.tick()['state'] == 'choose' and a.proposal[0] == 1
        assert a.selected is None and not b.authority.entries
        with pytest.raises(ValueError):
            a.choose(0)
        with pytest.raises(ValueError):
            b.dispatch(dict(packet, op='info'))
    a.choose(1)
    assert a.state == 'ready' and a.selected == choices[1]
    assert b.authority.entries[key].rights == {'sessions'} and key not in b.handoffs
    with pytest.raises(ValueError):
        b.dispatch(packet)


@pytest.mark.parametrize('change', [dict(member='mom'), dict(proof='a'*64), dict(sid='../bad'),
                                    dict(sid=SID+'?param=1'), dict(title='hidden'), dict(project='/demo')])
def test_wrong_login_or_payload(setup, change):
    b, key, packet, choices, _ = setup
    a = native.Assistant(b.control,'dad',key,choices,current=True)
    a.tick()
    with pytest.raises(ValueError):
        b.dispatch(dict(packet, **change))
    assert a.tick()['state'] == 'choose' and not a.proposal


@pytest.mark.parametrize('ambiguous', [True, False])
def test_no_unique_choice(setup, ambiguous):
    b, key, packet, choices, _ = setup
    allowed = choices + (native.Choice('duplicate','/demo-private',SID),) if ambiguous else choices[:1]
    a = native.Assistant(b.control,'dad',key,allowed,current=True)
    a.tick()
    b.dispatch(packet)
    assert '无法唯一核对' in a.tick()['message'] and not a.proposal
    with pytest.raises(ValueError):
        a.choose(0)
    assert not b.authority.entries


def test_timeout_replay_and_relock(setup):
    b, key, packet, choices, now = setup
    a = native.Assistant(b.control,'dad',key,choices,current=True)
    a.tick()
    b.dispatch(packet)
    for now[0] in (110,120,129):
        a.tick()
    old = a.proposal[1]
    now[0] = 130
    with pytest.raises(ValueError):
        a.choose(1)
    assert not b.authority.entries
    assert b.dispatch(packet) == 'queued'
    with pytest.raises(ValueError):
        b.control(dict(op='pick_current', member='dad', reference=key, sid=SID, project='/demo', ticket=old))
    a.tick()
    assert a.proposal[1] != old
    a.end()
    assert key not in b.handoffs
    with pytest.raises(ValueError):
        b.dispatch(packet)
