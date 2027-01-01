"""A single-use rendezvous. Only the independent control pipe may accept it."""
from dataclasses import dataclass
import json
import secrets

from scripts.task_grants import Grant
from scripts.progress_window import ProgressBroker, Window, identity


@dataclass
class Offer:
    owner: str
    selection: str
    grant: Grant
    source: tuple
    ticket: str
    phone: str = ''
    digits: str = ''
    window: Window | None = None


class ShareBroker(ProgressBroker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offers = {}

    def _drop(self, member):
        row = self.offers.pop(member, None)
        if row and row.window and self.authority.entries.get(row.phone) is row.window:
            self.authority.entries[row.phone] = None

    def _current(self, member):
        row = self.offers.get(member)
        if row:
            a = self.authority
            if (a.entries.get(row.owner) is not row.grant or a.clock() >= (row.window or row.grant).deadline
                    or (row.phone in a.entries and not row.window)
                    or (row.window and a.entries.get(row.phone) is not row.window)):
                self._drop(member)
                return None
        return row

    def control(self, data):
        a = self.authority
        with a.lock:
            if isinstance(data, dict) and data.get('op') == 'watch':
                raise ValueError('paired review required')
            if data == {'op': 'pending'}:
                a.require_link()
                for member in list(self.offers):
                    row = self._current(member)
                    if row and row.phone and not row.window:
                        return json.dumps(dict(ticket=row.ticket, digits=row.digits, member=member))
                return '{}'
            if isinstance(data, dict) and data.get('op') in ('accept', 'decline'):
                a.require_link()
                if set(data) != {'op', 'ticket'} or not a.valid(data['ticket']):
                    raise ValueError
                for member in list(self.offers):
                    row = self._current(member)
                    if not row or row.ticket != data['ticket'] or not row.phone or row.window:
                        continue
                    if data['op'] == 'decline':
                        self._drop(member)
                        return 'declined'
                    grant = row.grant
                    try:
                        if identity(self.sessions.home/'sessions'/grant.sid) != row.source:
                            raise ValueError('source changed')
                        super().control(dict(op='watch', reference=row.phone, member=member,
                                             sid=grant.sid, project=grant.project,
                                             seconds=300, selection=row.selection))
                        row.window = a.entries[row.phone]
                        if row.window.source != row.source or a.clock() >= grant.deadline:
                            raise ValueError('stale approval')
                    except (OSError, ValueError) as exc:
                        self._drop(member)
                        raise ValueError('share unavailable') from exc
                    return 'shared'
                raise ValueError('stale confirmation')
            result = super().control(data)
            if result == 'revoked':
                for member in list(self.offers):
                    self._current(member)
            return result

    def dispatch(self, packet):
        if not isinstance(packet, dict) or packet.get('op') != 'share':
            return super().dispatch(packet)
        a = self.authority
        if (set(packet) != {'op','proof','member','selection','sid','action'}
                or not a.valid(packet['selection']) or not isinstance(packet['member'], str)):
            raise ValueError
        key = a.identify(packet['proof'], self.generation)
        member, selection, sid = packet['member'], packet['selection'], packet['sid']
        action = packet['action']
        with a.lock:
            a.require_link()
            row = self._current(member)
            if action == 'offer':
                grant = a.check(key, member, dict(op='info', sid=sid))
                if row and row.owner == key and row.selection != selection:
                    self._drop(member)
                    row = None
                if not row:
                    source = identity(self.sessions.home/'sessions'/grant.sid)
                    row = Offer(key, selection, grant, source, secrets.token_hex(32))
                    self.offers[member] = row
            if not row or row.selection != selection or row.grant.sid != sid:
                return {'state': 'absent'}
            if action == 'join':
                if key == row.owner or row.phone not in ('', key):
                    raise ValueError
                if not row.phone:
                    if key in a.entries:
                        raise ValueError
                    row.phone = key
                    row.digits = f'{secrets.randbelow(1000000):06d}'
            elif action not in ('offer', 'check', 'stop'):
                raise ValueError
            if key not in (row.owner, row.phone):
                return {'state': 'absent'}
            if action == 'stop':
                self._drop(member)
                return {'state': 'stopped'}
            left = max(0, int((row.window or row.grant).deadline - a.clock()))
            if row.window:
                return {'state': 'active', 'seconds': left}
            if row.phone:
                return {'state': 'pending', 'digits': row.digits, 'seconds': left}
            return {'state': 'offered', 'seconds': left}
