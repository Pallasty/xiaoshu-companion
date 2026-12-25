"""Synthetic forks: each parametrization starts from the same fixture, not its sibling."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from server.speech_handoff import Playback, SpeechHandoff


class Home:
    def __init__(self):
        self.now = 0.0
        self.hub = SpeechHandoff(clock=lambda: self.now, ttl_s=5)
        self.pad = self.connect_pad()
        self.phone = self.hub.connect(body_id='p', kind='phone', room='study', member='a')
        self.neighbor = self.hub.connect(body_id='n', kind='desktop', room='hall', member='b')
        self.other = self.hub.connect(body_id='o', kind='phone', room='bed', member='b')
        self.box = self.hub.connect(body_id='box', kind='esp32_box', room='kitchen', member='a')
        self.quiet = self.hub.connect(body_id='q', kind='pad', room='quiet', member='a', dnd=True)

    def connect_pad(self, member='a'):
        return self.hub.connect(body_id='t', kind='pad', room='hall', member=member)

    def ready(self, *, private=False):
        ticket = self.hub.start('s', self.pad, private=private)
        assert ticket and ticket.turn_id == 's' and ticket.body_id == 't'
        assert ticket.member_id == 'a' and ticket.expires_at == 5
        assert self.hub.status('s') == Playback.READY
        return ticket

    def send(self, ticket, *, authorized=False):
        route = self.hub.dispatch(ticket, 'synthetic', private_authorized=authorized)
        assert route and route.ok and route.target_body_ids == (ticket.body_id,)
        assert route.lease_id == ticket.lease_id and route.reply_text == 'synthetic'
        assert self.hub.status(ticket.turn_id) == Playback.DISPATCHED
        return route


@pytest.fixture
def home():
    return Home()


@pytest.fixture
def ready(home):
    return home.ready()


@pytest.fixture
def sent(home, ready):
    return home.send(ready)


@pytest.mark.parametrize('branch', [
    'continue', 'same_task_other_room', 'same_body_new_task', 'same_room_other_member',
    'same_member_other_room', 'different_member_and_room', 'quiet', 'other_member',
    'busy_destination', 'public_box', 'near_deadline',
])
def test_before_send(home, ready, branch):
    h = home.hub
    if branch == 'continue':
        pass
    elif branch == 'same_task_other_room':
        assert h.start('s', home.other, private=False) is None
    elif branch == 'same_body_new_task':
        assert h.start('other', home.pad, private=False) is None
    elif branch == 'same_room_other_member':
        assert h.start('other', home.neighbor, private=False) is None
    elif branch == 'same_member_other_room':
        assert h.start('other', home.phone, private=False) is None
    elif branch == 'different_member_and_room':
        other = h.start('other', home.other, private=False)
        assert other
        home.send(other)
        assert h.played(home.other, 'other', other.lease_id)
    elif branch == 'busy_destination':
        busy = h.connect(body_id='b', kind='phone', room='study', member='b')
        assert h.start('other', busy, private=False)
        assert h.handoff(ready, home.phone) is None
    elif branch == 'near_deadline':
        home.now = 4.9
        assert h.handoff(ready, home.phone) is None
    else:
        target = {'quiet': home.quiet, 'other_member': home.other, 'public_box': home.box}[branch]
        assert h.handoff(ready, target) is None
    # Failed competing requests never silence the original owner.
    home.send(ready)
    assert h.played(home.pad, 's', ready.lease_id)
    assert h.status('s') == Playback.PLAYED


@pytest.mark.parametrize('branch', ['phone', 'room_move', 'return', 'same_id', 'disconnect_resume',
                                    'disconnect_transfer', 'stop', 'ttl', 'disconnect_ttl'])
def test_transfer_or_revoke(home, ready, branch):
    h = home.hub
    home.now = 2
    if branch.startswith('disconnect'):
        assert h.disconnect(home.pad)
        assert h.status('s') == Playback.PAUSED
        assert h.dispatch(ready, 'stale') is None
        assert h.start('s', home.phone, private=False) is None
    if branch in ('stop', 'ttl', 'disconnect_ttl'):
        if branch == 'stop':
            assert h.stop(ready)
        else:
            home.now = 5
        assert h.status('s') == Playback.CANCELLED
        assert not h.handoff(ready, home.phone)
        assert not h.dispatch(ready, 'late')
        assert not h.start('s', home.phone, private=False)
        return
    target = home.phone
    if branch == 'room_move':
        target = h.connect(body_id='t', kind='pad', room='bedroom', member='a')
    elif branch in ('same_id', 'disconnect_resume'):
        target = home.connect_pad()
    elif branch == 'return':
        via = h.handoff(ready, home.phone)
        assert via
        target = home.pad
    next_ticket = h.handoff(via if branch == 'return' else ready, target)
    assert next_ticket and next_ticket.lease_id != ready.lease_id
    assert next_ticket.expires_at == ready.expires_at
    if branch == 'return':
        assert not h.dispatch(via, 'stale')
    if target.body_id == 't' and target is not home.pad:
        assert not h.disconnect(home.pad)
    assert not h.dispatch(ready, 'stale') and not h.stop(ready)
    assert not h.handoff(ready, home.phone)
    home.send(next_ticket)
    assert not h.played(home.pad, 's', ready.lease_id)
    assert h.played(target, 's', next_ticket.lease_id)


@pytest.mark.parametrize('branch', ['complete', 'wrong_connection', 'wrong_segment', 'wrong_lease',
                                    'disconnect', 'reconnect', 'stop', 'missing_ack'])
def test_after_send(home, ready, sent, branch):
    h = home.hub
    assert not h.dispatch(ready, 'duplicate')
    assert not h.handoff(ready, home.phone)
    if branch == 'disconnect':
        assert h.disconnect(home.pad)
    elif branch == 'reconnect':
        replacement = home.connect_pad()
        assert not h.played(replacement, 's', sent.lease_id)
    elif branch == 'stop':
        assert h.stop(ready)
    elif branch == 'missing_ack':
        home.now = 5
    else:
        if branch == 'wrong_connection':
            assert not h.played(home.phone, 's', sent.lease_id)
            assert not h.played(replace(home.pad), 's', sent.lease_id)
        if branch == 'wrong_segment':
            assert not h.played(home.pad, 'other', sent.lease_id)
        if branch == 'wrong_lease':
            assert not h.played(home.pad, 's', 'bogus')
        assert h.status('s') == Playback.DISPATCHED
        assert h.played(home.pad, 's', sent.lease_id)
    assert h.status('s') == (Playback.UNKNOWN if branch in (
        'stop', 'missing_ack', 'disconnect', 'reconnect') else Playback.PLAYED)
    assert not h.played(home.pad, 's', sent.lease_id)
    assert not h.dispatch(ready, 'duplicate') and not h.handoff(ready, home.phone)
    assert not h.start('s', home.phone, private=False)


@pytest.mark.parametrize('branch', ['continue', 'relock', 'lost', 'switch_back', 'denied', 'new_device'])
def test_private(home, branch):
    h = home.hub
    ticket = home.ready(private=True)
    assert not h.handoff(ticket, home.phone)
    if branch == 'continue':
        home.send(ticket, authorized=True)
        assert h.played(home.pad, 's', ticket.lease_id)
        return
    if branch == 'relock':
        assert h.stop(ticket)
    elif branch == 'lost':
        assert h.disconnect(home.pad)
    elif branch == 'switch_back':
        home.connect_pad('b')
        home.connect_pad('a')
    elif branch == 'new_device':
        home.connect_pad()
    else:
        assert not h.dispatch(ticket, 'private')
    assert h.status('s') == Playback.CANCELLED
    assert not h.dispatch(ticket, 'late', private_authorized=True)
    assert not h.start('s', home.phone, private=True)


def test_public_terminal_and_ledger_limits(home):
    h = home.hub
    assert not h.start('private', home.box, private=True)
    assert not h.start('bad', home.quiet, private=False)
    ticket = h.start('public', home.box, private=False)
    assert ticket and not ticket.member_id
    assert not h.played(home.box, 'public', ticket.lease_id)
    assert not h.dispatch(replace(ticket), 'stale')
    home.send(ticket)
    assert h.played(home.box, 'public', ticket.lease_id)
    tiny = SpeechHandoff(capacity=1)
    pad = tiny.connect(body_id='k', kind='pad', room='kitchen')
    assert tiny.stop(tiny.start('one', pad, private=False))
    assert not tiny.start('two', pad, private=False)
    assert tiny.status('one') == Playback.CANCELLED


def test_invalid_time_and_thread_cannot_grant_ownership(home, ready):
    with pytest.raises(ValueError):
        SpeechHandoff(ttl_s=float('inf'))
    for invalid in [-1, float('nan')]:
        home.now = invalid
        with pytest.raises(ValueError):
            home.hub.dispatch(ready, 'late')
    home.now = 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError):
            pool.submit(home.hub.dispatch, ready, 'other thread').result()
    home.send(ready)


@pytest.mark.parametrize('first,second', [('pad', 'other'), ('other', 'pad')])
def test_competing_requests_in_both_arrival_orders(home, first, second):
    # Different rooms AND members: only the shared segment ID prevents duplication.
    h = home.hub
    winner, loser = getattr(home, first), getattr(home, second)
    ticket = h.start('s', winner, private=False)
    assert ticket and not h.start('s', loser, private=False)
    home.send(ticket)
    assert h.played(winner, 's', ticket.lease_id)
    assert not h.start('s', loser, private=False)


def test_late_stop_and_receipt_cannot_consume_next_segment(home, ready, sent):
    h = home.hub
    assert h.played(home.pad, 's', sent.lease_id)
    next_ticket = h.start('next', home.pad, private=False)
    assert next_ticket
    home.send(next_ticket)
    assert not h.stop(ready)
    assert not h.played(home.pad, 'next', sent.lease_id)
    assert h.status('next') == Playback.DISPATCHED
    assert h.played(home.pad, 'next', next_ticket.lease_id)
