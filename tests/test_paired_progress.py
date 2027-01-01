"""One pre-authorized synthetic source. No live desktop, sessions or credentials."""
import json
from types import SimpleNamespace
import pytest

from scripts import desktop_companion as native
from scripts.paired_progress import PairedBroker
from scripts.verify_task_boundary import seed, SID, OTHER
from server.task_broker import credentials
from server.freehand_sessions import FreehandSessions


@pytest.fixture
def link(tmp_path, monkeypatch):
    seed(tmp_path)
    now = [0]
    monkeypatch.setattr('scripts.task_broker.clock', lambda: now[0])
    monkeypatch.setattr(native,'clock',lambda:now[0])
    monkeypatch.setattr(native,'time',SimpleNamespace(monotonic=lambda:now[0]))
    b = PairedBroker(tmp_path, {'/demo'})
    a = native.Assistant(b.control, 'dad', None, (native.Choice('demo','/demo',SID),), current=True)
    desk, phone = [credentials('dad', label, b.generation) for label in ('desktop','mobile')]
    return a,b,desk,phone,now


def pending(link):
    a,b,desk,_,_=link
    assert a.tick()['state'] == 'link' and a.reference is None
    reply = b.dispatch(dict(desk,op='link'))
    status = a.tick()
    assert set(reply)=={'digits'} and len(reply['digits'])==6 and reply['digits']==status['digits']
    assert status['linking'] and a.reference is None


def test_no_grant_before_native_and_explicit_choice(link,monkeypatch):
    a,b,desk,phone,_=link
    with monkeypatch.context() as m:
        m.setattr(FreehandSessions,'session_info',lambda *_:pytest.fail('opened before approval'))
        pending(link)
        for packet in [dict(desk,op='suggest',sid=SID),dict(phone,op='link'),dict(desk,op='link_accept',ticket=a.ticket)]:
            with pytest.raises(ValueError):
                b.dispatch(packet)
        a.decide(a.ticket,True)
        a.tick()
        assert a.reference and not b.authority.entries
        for who, sid in [(phone,SID),(desk,OTHER)]:
            with pytest.raises(ValueError):
                b.dispatch(dict(who,op='suggest',sid=sid))
        assert b.dispatch(dict(desk,op='suggest',sid=SID))=='queued'
        a.tick()
        assert a.selected is None and not b.authority.entries
    a.choose(0)
    assert set(b.dispatch(dict(desk,op='selected')))=={'id','updated'}
    for op in ['sessions','info','tasks','history','simulate','prepare']:
        with pytest.raises(ValueError):
            b.dispatch(dict(desk,op=op))
    a.end()
    with pytest.raises(ValueError):
        b.dispatch(dict(desk,op='selected'))


@pytest.mark.parametrize('reason',['decline','late','logout','wrong','expired'])
def test_closed_link_never_reused(link,reason):
    a,b,desk,_,now=link
    pending(link)
    ticket = a.ticket
    if reason=='decline': a.decide(ticket,False)
    elif reason=='late':
        now[0]=15
        a.decide(ticket,True)
    elif reason=='logout':
        b.dispatch(dict(desk,op='revoke'))
    elif reason=='wrong': a.decide('wrong',True)
    else:
        for now[0] in (10,20): b.control({'op':'pulse'})
        now[0]=30
    with pytest.raises(ValueError):
        b.control(dict(op='link_accept',ticket=ticket))
    with pytest.raises(ValueError):
        b.dispatch(dict(desk,op='link'))
    assert not a.reference and not b.handoffs


def test_single_scope_and_control_only(link):
    a,b,desk,_,_=link
    with pytest.raises(ValueError):
        native.Assistant(b.control,'dad',None,a.choices*2,current=True)
    a.tick()
    for packet in [dict(desk,member='mom',op='link'),dict(desk,op='link',sid=SID)]:
        with pytest.raises(ValueError):
            b.dispatch(packet)
    assert json.loads(b.control({'op':'link_state'}))=={'state':'waiting'}
    with pytest.raises(ValueError):
        b.control(dict(op='approve',member='dad',project='/demo',reference='a'*64,sid=SID,ttl=45,rights=['sessions']))


def test_confirmed_end_is_checkable_not_readable(link):
    a,b,desk,phone,_ = link
    pending(link)
    a.decide(a.ticket,True)
    a.tick()
    b.dispatch(dict(desk,op='suggest',sid=SID))
    a.tick()
    a.choose(0)
    request = dict(op='share', selection='b'*64, sid=SID)
    b.dispatch(dict(request, **desk, action='offer'))
    b.dispatch(dict(request, **phone, action='join'))
    a.tick()
    a.decide(a.ticket,True)
    a.end()
    for who in desk,phone:
        assert b.dispatch(dict(request, **who, action='check')) == {'state':'absent'}
        with pytest.raises(ValueError):
            b.dispatch(dict(request, **who, op='progress'))
    b.authority.disconnect()
    with pytest.raises(ValueError):
        b.dispatch(dict(request, **phone, action='check'))
