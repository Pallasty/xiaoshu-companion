"""One native link, one pre-authorized task. The browser cannot supply the scope."""
import json
import os
import re
import secrets

from scripts.progress_share import ShareBroker
from server.freehand_sessions import _SID


class PairedBroker(ShareBroker):
    pick_operation = 'pick_current'

    def __init__(self, root, projects):
        if len(projects) != 1:
            raise ValueError('one approved project required')
        super().__init__(root, projects)
        self.root = root
        self.member = self.sid = self.key = self.ticket = None
        self.phase = 'new'
        self.until = 0

    def _live(self):
        a = self.authority
        a.require_link()
        if self.phase in ('waiting', 'confirm') and a.clock() >= self.until:
            self._end()
        if self.phase == 'ended':
            raise ValueError('start a new pairing')

    def _end(self):
        self.phase = 'ended'
        self.ticket = None
        if self.key:
            super().control(dict(op='revoke', reference=self.key))

    def control(self, data):
        if not isinstance(data, dict):
            raise ValueError
        op = data.get('op')
        with self.authority.lock:
            if op == 'revoke':
                result = super().control(data)
                if data['reference'] == self.key:
                    self.phase, self.ticket = 'ended', None
                return result
            if data == {'op':'link_end'}:
                self._end()
                return 'ended'
            self._live()
            if op == 'pulse':
                return super().control(data)
            if op == 'link_listen' and self.phase == 'new' and set(data) == {'op','member','project','sid'}:
                member, sid = data['member'], data['sid']
                if (not isinstance(member,str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}',member)
                        or not self.authority.valid_sid(sid) or data['project'] not in self.projects):
                    raise ValueError
                self.member, self.sid = member, sid
                self.phase, self.until = 'waiting', self.authority.clock() + 120
                return 'listening'
            if data == {'op':'link_state'}:
                if self.phase == 'confirm':
                    return json.dumps(dict(state='confirm', digits=self.digits, ticket=self.ticket))
                return json.dumps(dict(state=self.phase))
            if (op == 'link_accept' and self.phase == 'confirm' and set(data) == {'op','ticket'}
                    and data['ticket'] == self.ticket and self.key not in self.authority.entries):
                self.phase, self.ticket = 'linked', None
                return self.key  # independent native pipe only
            if self.phase != 'linked':
                raise ValueError('local confirmation required')
            if op in (self.pick_operation, 'desktop_state') or (
                    self.pick_operation == 'pick_current' and op in ('listen_current', 'get_current')):
                if data.get('reference') != self.key or data.get('member', self.member) != self.member:
                    raise ValueError
                if op == self.pick_operation and (data.get('sid') != self.sid or data.get('project') not in self.projects):
                    raise ValueError
            elif op not in ('accept','decline'):
                raise ValueError
            return super().control(data)

    def dispatch(self, packet):
        if not isinstance(packet, dict):
            raise ValueError
        op = packet.get('op')
        if op == 'revoke':
            return super().dispatch(packet)
        with self.authority.lock:
            key = self.authority.identify(packet.get('proof'), self.generation)
            # A confirmed local stop is distinct from a disconnected controller.
            # Return no task information, and only to a withdrawn participant.
            if (self.phase == 'ended' and op == 'share' and packet.get('action') == 'check'
                    and set(packet) == {'op','action','member','proof','selection','sid'}
                    and packet['member'] == self.member and packet['sid'] == self.sid
                    and key in self.authority.entries and self.authority.entries[key] is None):
                self.authority.require_link()
                return {'state':'absent'}
            self._live()
            if packet.get('member') != self.member:
                raise ValueError
            if op == 'link' and set(packet) == {'op','member','proof'}:
                if self.phase != 'waiting' or key in self.authority.entries:
                    raise ValueError('link unavailable')
                self.key, self.phase = key, 'confirm'
                self.until = self.authority.clock() + 30
                self.ticket = secrets.token_hex(32)
                self.digits = f'{secrets.randbelow(1000000):06d}'
                return {'digits':self.digits}
            if self.phase != 'linked' or op not in ('suggest','selected','share','progress'):
                raise ValueError
            if op in ('suggest','selected') and key != self.key:
                raise ValueError
            if op == 'suggest' and (self.pick_operation != 'pick_current' or packet.get('sid') != self.sid):
                raise ValueError
        return super().dispatch(packet)


def check_mount(root):
    # This is a private staging tree, never the user's Freehand home.
    sessions = root/'sessions'
    if (not os.statvfs(root).f_flag & os.ST_RDONLY or set(root.iterdir()) != {sessions,root/'view'}
            or sessions.is_symlink()):
        raise ValueError('isolated root required')
    entry, = sessions.iterdir()
    if (not _SID.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir()
            or not os.statvfs(entry).f_flag & os.ST_RDONLY):
        raise ValueError('one read-only session required')
