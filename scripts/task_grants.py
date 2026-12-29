"""Ephemeral, independently approved grants. Never export this state into Web."""
from dataclasses import dataclass
import re
from threading import RLock

from server.freehand_sessions import _SID
from server.task_broker import fingerprint

RIGHT = {'receipt': 'simulate', 'tasks': 'tasks', 'sessions': 'sessions', 'info': 'sessions', 'history': 'history',
         'prepare': 'simulate', 'simulate': 'simulate'}


@dataclass(frozen=True)
class Grant:
    member: str
    project: str
    sid: str
    rights: frozenset[str]
    deadline: float


class Authority:
    def __init__(self, projects, clock):
        self.projects = projects
        self.clock = clock
        self.lock = RLock()
        self.until = clock() + 20
        self.closed = False
        self.entries: dict[str, Grant | None] = {}

    def disconnect(self):
        with self.lock:
            self.closed = True
            for key in self.entries:
                self.entries[key] = None

    def require_link(self):
        with self.lock:
            if self.closed or self.clock() >= self.until:
                self.disconnect()
                raise ValueError('restart and reauthorize')

    def pulse(self):
        with self.lock:
            self.require_link()
            self.until = self.clock() + 20
            return 'alive'

    @staticmethod
    def valid(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)

    def decide(self, data):
        """Trusted local input only. Revocation also tombstones unapproved references."""
        if not isinstance(data, dict) or not self.valid(data.get('reference')):
            raise ValueError
        key = data['reference']
        with self.lock:
            if key not in self.entries and len(self.entries) >= 192:
                raise ValueError
            if data.get('op') == 'revoke' and set(data) == {'op', 'reference'}:
                self.entries[key] = None
                return 'revoked'
            self.require_link()
            if (set(data) != {'op', 'reference', 'project', 'member', 'sid', 'ttl', 'rights'}
                    or data['op'] != 'approve' or key in self.entries):
                raise ValueError
            sid, member, rights = data['sid'], data['member'], data['rights']
            if (not isinstance(member, str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member)
                    or not isinstance(sid, str) or not _SID.fullmatch(sid)
                    or data['project'] not in self.projects or type(data['ttl']) is not int
                    or not 1 <= data['ttl'] <= 45 or not isinstance(rights, list) or not rights
                    or any(r not in RIGHT.values() for r in rights) or len(set(rights)) != len(rights)):
                raise ValueError
            self.entries[key] = Grant(member, data['project'], sid, frozenset(rights), self.clock() + data['ttl'])
            return 'approved'

    def check(self, key, member, data):
        with self.lock:
            self.require_link()
            entry = self.entries.get(key)
            if (not entry or entry.member != member or self.clock() >= entry.deadline
                    or RIGHT.get(data.get('op')) not in entry.rights
                    or ('sid' in data and entry.sid != data['sid'])):
                raise ValueError('not authorized')
            return entry

    def identify(self, proof, generation):
        if not self.valid(proof):
            raise ValueError
        return fingerprint(proof, generation)
