"""A single-use rendezvous. Only the independent control pipe may accept it."""
from dataclasses import dataclass
import json
import secrets
import re

from scripts.task_grants import Grant
from server.freehand_sessions import FreehandSessions, _SID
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
        self.picked = {}
        # Hints carry no grant. They exist only for a pre-bound desktop login.
        self.handoffs = {}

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

    def _desktop_state(self, key):
        # Local control pipe only. Never scan tasks while waiting for a phone.
        a = self.authority
        a.require_link()
        grant = a.entries.get(key)
        if not grant or key not in self.picked:
            return {'state': 'ended'}
        row = self._current(grant.member)
        if row is None or row.owner != key:
            return {'state': 'ready' if a.clock() < grant.deadline else 'ended'}
        if row.window:
            return {'state': 'active', 'seconds': max(0, int(row.window.deadline - a.clock()))}
        if row.phone:
            return {'state': 'pending', 'ticket': row.ticket, 'digits': row.digits}
        return {'state': 'offered'}

    def _handoff(self, key, member):
        a = self.authority
        a.require_link()
        if (not a.valid(key) or key in a.entries or not isinstance(member, str)
                or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member)):
            raise ValueError('desktop unavailable')
        hint = self.handoffs.get(key)
        if not hint or hint['member'] != member:
            raise ValueError('desktop not linked')
        if hint.get('until', 0) <= a.clock():
            hint = self.handoffs[key] = {'member':member}
        return hint

    def _pick(self, data):
        if set(data) != {'op', 'member', 'reference', 'sid', 'project'}:
            raise ValueError('invalid selection')
        key = data['reference']
        if key in self.handoffs:
            hint = self._handoff(key, data['member'])
            if 'sid' in hint:
                raise ValueError('confirm pending handoff first')
            self.handoffs.pop(key)
        result = super().control(dict(data, op='approve', ttl=45, rights=['sessions']))
        grant = self.authority.entries[key]
        try:
            FreehandSessions(self.sessions.home, {grant.project}).session_info(grant.sid)
            self.picked[key] = identity(self.sessions.home/'sessions'/grant.sid)
        except (ValueError, OSError) as exc:
            self.authority.entries[key] = None
            raise ValueError('task unavailable') from exc
        return result

    def control(self, data):
        a = self.authority
        with a.lock:
            if isinstance(data, dict) and data.get('op') in ('listen_current', 'get_current', 'pick_current'):
                a.require_link()
                key, member, op = data.get('reference'), data.get('member'), data['op']
                fields = {'op','member','reference'}
                if op == 'listen_current':
                    if (set(data) != fields or not a.valid(key) or not isinstance(member, str)
                            or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member) or key in a.entries
                            or key in self.handoffs or len(self.handoffs) >= 192):
                        raise ValueError('invalid binding')
                    self.handoffs[key] = {'member':member}
                    return 'listening'
                hint = self._handoff(key, member)
                if op == 'get_current' and set(data) == fields:
                    return json.dumps({k:hint[k] for k in ('sid','ticket') if k in hint})
                if (op != 'pick_current' or set(data) != fields | {'sid','ticket','project'}
                        or 'ticket' not in hint or data['ticket'] != hint['ticket'] or data['sid'] != hint['sid']):
                    raise ValueError('current task changed')
                self.handoffs.pop(key)
                return self._pick(dict(op='desktop_pick', member=member, reference=key,
                                       sid=hint['sid'], project=data['project']))
            if isinstance(data, dict) and data.get('op') == 'desktop_pick':
                return self._pick(data)
            if isinstance(data, dict) and data.get('op') == 'watch':
                raise ValueError('paired review required')
            if (isinstance(data, dict) and set(data) == {'op','reference'}
                    and data['op'] == 'desktop_state' and a.valid(data['reference'])):
                return json.dumps(self._desktop_state(data['reference']))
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
                self.handoffs.pop(data['reference'], None)
                for member in list(self.offers):
                    self._current(member)
            return result

    def dispatch(self, packet):
        if isinstance(packet, dict) and packet.get('op') == 'suggest':
            if (set(packet) != {'op','member','proof','sid'} or not isinstance(packet['sid'], str)
                    or not _SID.fullmatch(packet['sid'])):
                raise ValueError('one reference only')
            a = self.authority
            with a.lock:
                key = a.identify(packet['proof'], self.generation)
                hint = self._handoff(key, packet['member'])
                if 'sid' in hint:
                    raise ValueError('already pending')
                hint.update(sid=packet['sid'], ticket=secrets.token_hex(32), until=a.clock()+30)
                return 'queued'

        if (isinstance(packet, dict) and packet.get('op') == 'selected'
                and set(packet) == {'op','proof','member'}):
            a = self.authority
            key = a.identify(packet['proof'], self.generation)
            check = {'op': 'sessions'}
            grant = a.check(key, packet['member'], check)
            if key not in self.picked or identity(self.sessions.home/'sessions'/grant.sid) != self.picked[key]:
                raise ValueError('desktop selection required')
            info = FreehandSessions(self.sessions.home, {grant.project}).session_info(grant.sid)
            if a.check(key, packet['member'], check) is not grant:
                raise ValueError('selection changed')
            return {'id': grant.sid, 'updated': info['updated']}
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
                    if key in self.picked and source != self.picked[key]:
                        raise ValueError('source changed')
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
