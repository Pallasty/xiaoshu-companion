"""Only explicitly supplied synthetic choices; never inspect a user's task tree."""
import pytest

from scripts import desktop_companion as native
from scripts.progress_share import ShareBroker
from scripts.verify_task_boundary import seed, SID
from server.freehand_sessions import FreehandSessions
from server.task_broker import credentials, fingerprint


@pytest.fixture
def pair(tmp_path, monkeypatch):
    now = [0]
    asleep = [0]
    monkeypatch.setattr(native, 'clock', lambda: now[0])
    monkeypatch.setattr(native, 'time', type('Awake', (), {'monotonic':lambda: now[0]-asleep[0]}))
    monkeypatch.setattr('scripts.task_broker.clock', lambda: now[0])
    seed(tmp_path)
    b = ShareBroker(tmp_path, {'/demo'})
    desk, phone = [credentials('dad', code, b.generation) for code in ('D', 'P')]
    ref = fingerprint(desk['proof'], b.generation)
    assistant = native.Assistant(b.control, 'dad', ref, [native.Choice('demo','/demo',SID)])
    return assistant, b, desk, phone, now, asleep


def pending(pair):
    a, b, desk, phone, _, _ = pair
    a.choose(0)
    assert a.tick() == {'state':'ready'}
    assert set(b.dispatch(dict(desk, op='selected'))) == {'id','updated'}
    offer = dict(op='share', sid=SID, selection='a'*64)
    assert b.dispatch(dict(offer, **desk, action='offer'))['state'] == 'offered'
    assert a.tick() == {'state':'offered'}
    digits = b.dispatch(dict(offer, **phone, action='join'))['digits']
    assert a.tick()['digits'] == digits
    return dict(offer, **phone, op='progress')


def test_explicit_only(pair):
    a, b, desk, _, _, _ = pair
    assert a.tick() == {'state':'choose'} and not b.authority.entries
    for n in (None, -1, True, 1):
        with pytest.raises(ValueError):
            a.choose(n)
    with pytest.raises(ValueError):
        b.dispatch(dict(desk, op='selected'))
    a.choose(0)
    with pytest.raises(ValueError):
        a.choose(0)
    with pytest.raises(ValueError):
        b.dispatch(dict(desk, op='history', sid=SID, before=0))


def test_controller_status_does_not_query_task(pair, monkeypatch):
    a, b, _, _, now, _ = pair
    query = pending(pair)
    a.decide(a.ticket, True)
    assert b.dispatch(query)
    monkeypatch.setattr(FreehandSessions,'session_info', lambda *_: pytest.fail('background query'))
    for now[0] in range(5, 300, 5):
        assert a.tick() == {'state':'active', 'seconds':300-now[0]}
    now[0] = 300
    assert a.tick() == {'state':'ended'}
    with pytest.raises(ValueError):
        b.dispatch(query)


@pytest.mark.parametrize('reason', ['wrong-ticket','cancel','late','timeout','close','link','resume'])
def test_local_terminal_paths(pair, reason):
    a, b, _, _, now, asleep = pair
    query = pending(pair)
    if reason == 'wrong-ticket':
        with pytest.raises(ValueError):
            a.decide('wrong', True)
        a.end()
    elif reason == 'cancel':
        a.decide(a.ticket, False)
    elif reason == 'late':
        now[0] = 15
        a.decide(a.ticket, True)
    elif reason == 'timeout':
        now[0] = 15
        a.tick()
    else:
        a.decide(a.ticket, True)
        assert b.dispatch(query)
        if reason == 'close':
            a.end()
        else:
            now[0] = 20 if reason == 'link' else 4
            asleep[0] = 0 if reason == 'link' else 3
            with pytest.raises(ValueError):
                a.tick()
    assert a.state == 'ended' and not a.ticket
    with pytest.raises(ValueError):
        b.dispatch(query)
    with pytest.raises(ValueError):
        a.choose(0)


def test_replaced_selection_before_offer(pair, tmp_path):
    a, b, desk, _, _, _ = pair
    a.choose(0)
    journal = tmp_path/'sessions'/SID/'log'/'journal.jsonl'
    journal.rename(journal.with_suffix('.old'))
    journal.touch()
    with pytest.raises(ValueError):
        b.dispatch(dict(desk, op='selected'))
    with pytest.raises(ValueError):
        b.dispatch(dict(desk, op='share', action='offer', sid=SID, selection='b'*64))
