"""Independent confirmation and two-end withdrawal. Only synthetic state."""
import json
import subprocess
from unittest.mock import patch

import pytest

from scripts.progress_review import review_once
from scripts.progress_share import ShareBroker
from scripts.verify_task_boundary import seed, SID
from server.task_broker import credentials, fingerprint


@pytest.fixture
def pair(tmp_path, monkeypatch):
    seed(tmp_path)
    now = [0]
    monkeypatch.setattr('scripts.task_broker.clock', lambda: now[0])
    broker = ShareBroker(tmp_path, {'/demo'})
    desk, phone, other = [dict(op='share', selection='a'*64, sid=SID,
                               **credentials('dad', t, broker.generation)) for t in ('A','B','C')]
    ref = fingerprint(desk['proof'], broker.generation)
    broker.control(dict(op='approve', member='dad', project='/demo', sid=SID,
                        reference=ref, rights=['sessions'], ttl=45))
    assert broker.dispatch(dict(desk, action='offer'))['state'] == 'offered'
    return broker, desk, phone, other, now


def test_no_delegation_or_web_approval(pair):
    broker, desk, phone, other, _ = pair
    with pytest.raises(ValueError):
        broker.dispatch(dict(desk, action='join'))
    assert broker.dispatch(dict(phone, member='mom', action='join')) == {'state':'absent'}
    assert broker.dispatch(dict(phone, selection='b'*64, action='join')) == {'state':'absent'}
    result = broker.dispatch(dict(phone, action='join'))
    assert set(result) == {'state', 'digits', 'seconds'}
    assert broker.dispatch(dict(other, action='check')) == {'state':'absent'}
    with pytest.raises(ValueError):
        broker.dispatch(dict(other, action='join'))
    with pytest.raises(ValueError):
        broker.dispatch(dict(phone, action='accept'))
    with pytest.raises(ValueError):
        broker.control(dict(op='watch', reference=fingerprint(phone['proof'], broker.generation),
                            member='dad', sid=SID, project='/demo', seconds=180, selection='a'*64))
    with pytest.raises(ValueError):
        broker.dispatch(dict(phone, op='progress'))


@pytest.mark.parametrize('actor', ['desktop', 'phone', 'desktop-logout', 'phone-logout'])
def test_either_terminal_can_end(pair, actor):
    broker, desk, phone, _, now = pair
    broker.dispatch(dict(phone, action='join'))
    ticket = json.loads(broker.control({'op':'pending'}))['ticket']
    accept = dict(op='accept', ticket=ticket)
    assert broker.control(accept) == 'shared'
    with pytest.raises(ValueError):
        broker.control(accept)
    for now[0] in range(10, 70, 10):
        broker.control({'op':'pulse'})
    assert broker.dispatch(dict(phone, action='check')) == {'state':'active', 'seconds':240}
    assert set(broker.dispatch(dict(phone, op='progress'))) == {'activity', 'updated'}
    who = desk if actor.startswith('desktop') else phone
    if 'logout' in actor:
        assert broker.dispatch(dict(op='revoke', proof=who['proof'], member='dad')) == 'revoked'
    else:
        assert broker.dispatch(dict(who, action='stop')) == {'state':'stopped'}
    with pytest.raises(ValueError):
        broker.dispatch(dict(phone, op='progress'))
    assert broker.dispatch(dict(desk, action='check')) == {'state':'absent'}


@pytest.mark.parametrize('failure', [subprocess.TimeoutExpired('test',15), OSError('unavailable'), None])
def test_native_decline_or_timeout(pair, failure):
    broker, _, phone, _, _ = pair
    broker.dispatch(dict(phone, action='join'))
    with patch('scripts.progress_review.subprocess.run', side_effect=failure) as run:
        run.return_value.returncode = 1
        assert review_once(broker.control) == 'declined'
        assert '--default-cancel' in run.call_args.args[0]
    assert review_once(broker.control) == 'idle'
    with pytest.raises(ValueError):
        broker.dispatch(dict(phone, op='progress'))


def test_cannot_confirm_old_selection_or_expired_offer(pair):
    broker, desk, phone, _, now = pair
    broker.dispatch(dict(phone, action='join'))
    ticket = json.loads(broker.control({'op':'pending'}))['ticket']
    broker.dispatch(dict(desk, action='offer', selection='b'*64))
    broker.dispatch(dict(phone, action='join', selection='b'*64))
    with pytest.raises(ValueError):
        broker.control(dict(op='accept', ticket=ticket))
    ticket = json.loads(broker.control({'op':'pending'}))['ticket']
    for now[0] in (15, 30, 45):
        broker.control({'op':'pulse'})
    with pytest.raises(ValueError):
        broker.control(dict(op='accept', ticket=ticket))
