"""Web client for the opt-in, project-limited task and Freehand rehearsal view."""
import asyncio
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import time

from .router_executor import require_mount, same_user
from .task_focus import TaskFocus

VIEW = 'XIAOSHU_TASK_VIEW'
HEARTBEAT_VIEW = 'XIAOSHU_HEARTBEAT_VIEW'


_binding = ContextVar('task_binding', default=None)


def credentials(member, token, generation):
    proof = hashlib.sha256(encode(['task-view-v2', generation, member, token])).hexdigest()
    return {'member': member, 'proof': proof}


def fingerprint(proof, generation):
    return hashlib.sha256(encode(['binding-v2', generation, proof])).hexdigest()


def endpoint(view=VIEW):
    folder = Path(os.environ[view])
    require_mount(folder)
    path, = folder.iterdir()
    info = path.lstat()
    if (not re.fullmatch(r'(?:tasks|heartbeat)-v2-[0-9a-f]{32}\.sock', path.name) or not stat.S_ISSOCK(info.st_mode)
            or info.st_uid != os.geteuid() or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
        raise ValueError('invalid task view')
    return path


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def receive(peer, limit):
    from .node_directory import _unique_object
    data = bytearray()
    until = time.monotonic() + 2
    while True:
        peer.settimeout(max(0, until - time.monotonic()))
        block = peer.recv(min(65536, limit + 1 - len(data)))
        if not block:
            break
        data.extend(block)
        if len(data) > limit:
            raise ValueError('oversize')
    return json.loads(data.decode(), object_pairs_hook=_unique_object)


def call(path, op, *, view=VIEW, **kwargs):
    auth = _binding.get()
    if not auth:
        raise ValueError('member binding required')
    try:
        if endpoint(view) != path:
            raise ValueError
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(2)
            peer.connect(str(path))
            if not same_user(peer):
                raise ValueError
            peer.sendall(encode(dict(op=op, **auth, **kwargs)))
            peer.shutdown(socket.SHUT_WR)
            response = receive(peer, 8 * 1024 * 1024)
        if type(response) is dict and set(response) == {'result'}:
            return response['result']
    except (OSError, RuntimeError, ValueError, KeyError):
        pass
    raise ValueError('task broker unavailable')


class _BoundClient:
    view = VIEW

    def __init__(self):
        try:
            if (any(k in os.environ for k in ('AGENT_BRIDGE_DB', 'XIAOSHU_PRESENCE_DB', 'XIAOSHU_FREEHAND_PROJECTS'))
                    or os.getenv('XIAOSHU_FREEHAND_SEND', '0') != '0'):
                raise ValueError
            home = Path(os.environ.get('FREEHAND_HOME') or Path.home() / '.freehand')
            if (any((folder / name).exists() for folder in (home, Path.home() / '.freehand')
                    for name in ('sessions', 'web.json')) or (Path.home() / '.local/share/agent-bridge/state.db').exists()
                    or (Path.home() / '.agent-bridge-secure/data/agent-bridge/state.db').exists()):
                raise ValueError
            self.path = endpoint(self.view)
        except (OSError, KeyError, ValueError, RuntimeError):
            raise RuntimeError('task_boundary_not_isolated') from None
        self.heartbeat_only = self.path.name.startswith('heartbeat-v2-')
        self.generation = self.path.stem.rsplit('-', 1)[-1]

    def bound(self, member, grant, method, *args, **kwargs):
        if not member or not grant:
            raise ValueError('member binding required')
        proof = credentials(member, grant, self.generation)
        marker = _binding.set(proof)
        try:
            return method(*args, **kwargs)
        finally:
            _binding.reset(marker)

    def reference(self, member, grant):
        return fingerprint(credentials(member, grant, self.generation)['proof'], self.generation)

    def revoke(self, member, grant):
        try:
            return self.bound(member, grant, call, self.path, 'revoke', view=self.view) == 'revoked'
        except ValueError:
            return False

    def heartbeat(self):
        if not self.heartbeat_only:
            raise ValueError('heartbeat unavailable')
        result = call(self.path, 'heartbeat', view=self.view)
        if not isinstance(result, dict) or set(result) != {'heartbeat'}:
            raise ValueError('invalid heartbeat')
        stamp = result['heartbeat']
        now = int(time.time())
        return {'checked_at': now, 'heartbeat': stamp if type(stamp) is int and 0 <= now - stamp <= 60 else None}


class HeartbeatClient(_BoundClient):
    """Independent view. No session, focus, send or task methods."""
    view = HEARTBEAT_VIEW

    @staticmethod
    def enabled(tasks):
        return (bool(os.environ.get(HEARTBEAT_VIEW)) and isinstance(tasks, TaskClient)
                and not tasks.heartbeat_only)

    def __init__(self, tasks):
        super().__init__()
        if (not self.enabled(tasks) or not self.heartbeat_only or self.path.parent == tasks.path.parent
                or self.generation == tasks.generation):
            raise RuntimeError('heartbeat_boundary_not_isolated')

    def checked_read(self):
        result = self.heartbeat()
        try:
            if endpoint(self.view) == self.path:
                return result
        except (KeyError, RuntimeError, OSError):
            pass
        raise ValueError('stale heartbeat generation')


class TaskClient(_BoundClient):
    def __init__(self):
        super().__init__()
        self.rehearsal = not self.heartbeat_only
        self.focus = TaskFocus()

    def sessions(self):
        return call(self.path, 'sessions')

    def session_info(self, sid):
        return call(self.path, 'info', sid=sid)

    def history(self, sid, before=0):
        return call(self.path, 'history', sid=sid, before=before)

    def can_send(self):
        return False

    def receipt(self, sid, ref):
        return call(self.path, 'receipt', sid=sid, ref=ref)

    def simulate(self, phase, sid, text, ticket):
        # Never transmit the grant, confirmation ticket or a model/tool envelope.
        ref = hashlib.sha256(ticket.encode('ascii')).hexdigest()
        return call(self.path, phase, sid=sid, text=text, ref=ref)


async def member_call(runtime, grant, method, *args, **kwargs):
    client = runtime.freehand_sessions
    if isinstance(client, TaskClient):
        member = runtime.verify_advanced_token(grant)
        if not member:
            raise ValueError('expired grant')
        result = await asyncio.to_thread(client.bound, member, grant.strip(), method, *args, **kwargs)
        if runtime.freehand_sessions is not client:
            raise ValueError('stale broker generation')
        return result
    return await asyncio.to_thread(method, *args, **kwargs)
