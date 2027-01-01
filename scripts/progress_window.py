"""Opt-in, finite progress view. Only the separate controller can open a window."""
from dataclasses import dataclass
from pathlib import Path
import re

from scripts.task_broker import Broker
from scripts.task_grants import Grant
from server.freehand_sessions import FreehandSessions


@dataclass(frozen=True)
class Window(Grant):
    selection: str
    source: tuple


def identity(folder: Path):
    # Reject a replaced session or journal. Normal append does not change inode.
    return tuple((s.st_dev, s.st_ino) for s in (folder.lstat(), (folder/'log/journal.jsonl').lstat()))


class ProgressBroker(Broker):
    def _source(self, sid):
        return identity(self.sessions.home/'sessions'/sid)

    def _progress(self, project, sid):
        info = FreehandSessions(self.sessions.home, {project}).session_info(sid)
        return {'activity': info['activity'], 'updated': info['updated']}

    def _baseline(self, project, sid):
        return self._progress(project, sid)

    def control(self, data):
        if not isinstance(data, dict):
            raise ValueError
        op = data.get('op')
        if op != 'watch':
            if op == 'approve' and (not isinstance(data.get('rights'), list)
                                    or any(r not in ('sessions', 'history') for r in data['rights'])):
                raise ValueError
            return super().control(data)
        if set(data) != {'op', 'reference', 'selection', 'member', 'project', 'sid', 'seconds'}:
            raise ValueError
        a = self.authority
        key, selection, member = data['reference'], data['selection'], data['member']
        project, sid, seconds = data['project'], data['sid'], data['seconds']
        if (not a.valid(key) or not a.valid(selection) or project not in a.projects
                or not isinstance(member, str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member)
                or not a.valid_sid(sid)
                or type(seconds) is not int or not 1 <= seconds <= 300):
            raise ValueError
        # Share the ordinary revocation table, never any ordinary rights. A watch
        # cannot be stacked onto a normal grant, renewed or reopened after revoke.
        with a.lock:
            a.require_link()
            if key in a.entries or len(a.entries) >= 192:
                raise ValueError
            try:
                self._baseline(project, sid)
                source = self._source(sid)
            except OSError as exc:
                raise ValueError('session unavailable') from exc
            a.require_link()
            a.entries[key] = Window(member, project, sid, frozenset(), a.clock()+seconds, selection, source)
            return 'watching'

    def dispatch(self, packet):
        if not isinstance(packet, dict) or packet.get('op') != 'progress':
            return super().dispatch(packet)
        if set(packet) != {'op', 'proof', 'member', 'sid', 'selection'}:
            raise ValueError
        a = self.authority
        key = a.identify(packet['proof'], self.generation)
        sid, member = packet['sid'], packet['member']

        def checked():
            with a.lock:
                a.require_link()
                entry = a.entries.get(key)
                if not isinstance(entry, Window):
                    # Desktop queries still require their unexpired ordinary grant.
                    return a.check(key, member, {'op': 'info', 'sid': sid})
                if (entry.member != member or entry.sid != sid or entry.selection != packet['selection']
                        or a.clock() >= entry.deadline):
                    raise ValueError('progress unavailable')
                return entry

        grant = checked()
        if isinstance(grant, Window) and self._source(sid) != grant.source:
            raise ValueError('session replaced')
        info = self._progress(grant.project, sid)
        if isinstance(grant, Window) and self._source(sid) != grant.source:
            raise ValueError('session replaced')
        if checked() is not grant:
            raise ValueError('authorization changed')
        return info
