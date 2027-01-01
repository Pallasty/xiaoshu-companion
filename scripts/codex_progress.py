"""One trusted desktop selection on an already initialized Codex App Server.

The independent controller supplies a private request/reply callable, not a URL
or a Codex home. It must pin the instance, multiplex replies and enforce timeout.
"""
import re
import secrets
import time
from uuid import UUID

from scripts.paired_progress import PairedBroker
from scripts.task_grants import Authority


class CodexAuthority(Authority):
    @staticmethod
    def valid_sid(sid):
        return isinstance(sid, str) and re.fullmatch('codex-[0-9a-f]{32}', sid)


def project_status(reply, request_id, thread_id, project):
    if (not isinstance(reply, dict) or reply.get('id') != request_id or 'error' in reply
            or 'method' in reply or not isinstance(reply.get('result'), dict)):
        raise ValueError('read unavailable')
    row = reply['result'].get('thread')
    if (not isinstance(row, dict) or row.get('id') != thread_id or row.get('cwd') != project
            or row.get('turns') != [] or type(row.get('updatedAt')) is not int
            or not 0 < row['updatedAt'] <= time.time() + 60 or not isinstance(row.get('status'), dict)):
        raise ValueError('unexpected thread metadata')
    status = row['status']
    if status.get('type') == 'active':
        flags = status.get('activeFlags')
        if (not isinstance(flags, list) or len(flags) > 2
                or any(f not in ('waitingOnApproval', 'waitingOnUserInput') for f in flags)
                or len(set(flags)) != len(flags)):
            raise ValueError('unexpected activity')
        activity = ('waiting_both' if len(flags) == 2 else 'approval' if 'waitingOnApproval' in flags
                    else 'input' if flags else 'running')
    elif status in ({'type': 'idle'}, {'type': 'notLoaded'}, {'type': 'systemError'}):
        activity = {'idle': 'idle', 'notLoaded': 'unloaded', 'systemError': 'error'}[status['type']]
    else:
        raise ValueError('unknown thread status')
    return {'activity': activity, 'updated': row['updatedAt']}


class CodexBroker(PairedBroker):
    authority_type = CodexAuthority
    pick_operation = 'desktop_pick'

    def __init__(self, root, *, member, project, thread_id, rpc):
        super().__init__(root, {project})
        if (not isinstance(thread_id, str) or str(UUID(thread_id)) != thread_id or thread_id[14] != '7'
                or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member) or not callable(rpc)
                or set(root.iterdir()) != {root/'view'}):
            raise ValueError('one authorized thread and an empty staging root required')
        self.alias = 'codex-' + secrets.token_hex(16)
        self._owner, self._thread, self._rpc = member, thread_id, rpc
        self.sessions = None

    def control(self, data):
        if isinstance(data, dict) and data.get('op') == 'link_listen':
            if data.get('member') != self._owner or data.get('sid') != self.alias:
                raise ValueError('wrong desktop scope')
        return super().control(data)

    def _source(self, sid):
        if sid != self.alias:
            raise ValueError('wrong selection')
        return self.generation, self.alias

    def _progress(self, project, sid):
        self._source(sid)
        if self.projects != (project,):
            raise ValueError('wrong project')
        ticket = secrets.token_hex(16)
        request = {'id': ticket, 'method': 'thread/read',
                   'params': {'threadId': self._thread, 'includeTurns': False}}
        try:
            reply = self._rpc(request, timeout=1.0)
        except Exception:
            # Transport exceptions can carry response text. Never forward or retry.
            raise ValueError('thread read unavailable') from None
        return project_status(reply, ticket, self._thread, project)
