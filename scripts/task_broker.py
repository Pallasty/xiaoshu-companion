"""Bounded foreground task view. No real send operation and no daemon credentials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import selectors
import sys
from contextlib import ExitStack, closing
import hashlib
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import stat
import time

from server.freehand_sessions import FreehandSessions, _SID
from server.router_executor import private_folder, same_user
from server.task_broker import encode, receive
from scripts.task_grants import Authority
from scripts.task_receipts import Ledger, ROLES


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def read_heartbeat(source: Path, node: str, project: str):
    """Only the newest timestamp for this exact AB identity; no session or plan reads."""
    info = source.lstat()
    if (not source.is_absolute() or not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or source.resolve(strict=True) != source):
        raise ValueError('invalid heartbeat source')
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=.4)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        if db.execute("SELECT type FROM sqlite_schema WHERE name='agent_presence'").fetchone() != ('table',):
            raise ValueError('invalid heartbeat source')
        stamp, = db.execute('''SELECT MAX(last_heartbeat_at) FROM agent_presence
            WHERE node COLLATE BINARY=? AND project COLLATE BINARY=? AND cwd COLLATE BINARY=?''',
                            (node, Path(project).name, project)).fetchone()
    return stamp if type(stamp) is int and 0 <= int(time.time()) - stamp <= 60 else None


class Broker:
    authority_type = Authority

    def __init__(self, root: Path, projects: set[str], ledger=None, *, heartbeat_node=None):
        private_folder(root)
        if not 1 <= len(projects) <= 16 or any(not Path(p).is_absolute() or '..' in Path(p).parts
                or not Path(p).name or str(Path(p)) != p for p in projects):
            raise ValueError('absolute project roots required')
        if len({Path(p).name for p in projects}) != len(projects):
            raise ValueError('ambiguous project name')
        if heartbeat_node is not None and (len(projects) != 1 or ledger is not None
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', heartbeat_node)):
            raise ValueError('one node, one project and no ledger required')
        self.heartbeat_used = False
        self.projects = tuple(sorted(projects))
        self.db = root / 'tasks.db'
        self.sessions = None if heartbeat_node else FreehandSessions(root, set(projects), allow_send=False)
        self.generation = secrets.token_hex(16)
        self.authority = self.authority_type(self.projects, lambda: clock(), heartbeat_node)
        self.ledger = None if heartbeat_node else (ledger or Ledger())
        self.pending = {}
        self.used = set()

    def control(self, data):
        if data == {'op': 'pulse'}:
            return self.authority.pulse()
        return self.authority.decide(data)

    def dispatch(self, packet):
        if not isinstance(packet, dict):
            raise ValueError
        data = packet.copy()
        member = data.pop('member', None)
        key = self.authority.identify(data.pop('proof', None), self.generation)
        if data == {'op': 'revoke'}:
            return self.control({'op': 'revoke', 'reference': key})
        grant = self.authority.check(key, member, data)
        if self.authority.heartbeat_node:
            # One attempt per process, even on source error, lost reply or a second grant.
            with self.authority.lock:
                self.authority.check(key, member, data)
                if self.heartbeat_used or data != {'op': 'heartbeat'}:
                    raise ValueError('heartbeat unavailable')
                self.heartbeat_used = True
            stamp = read_heartbeat(self.db, self.authority.heartbeat_node, grant.project)
            self.authority.check(key, member, data)
            return {'heartbeat': stamp}
        if data['op'] in ('prepare', 'simulate'):
            with self.authority.lock:
                self.authority.check(key, member, data)
                return self.handle(data, grant, key)
        result = self.handle(data, grant, key)
        self.authority.check(key, member, data)  # discard pages completed after revocation
        return result

    def tasks(self, limit, projects):
        if type(limit) is not int or not 1 <= limit <= 30 or not stat.S_ISREG(self.db.lstat().st_mode):
            raise ValueError
        slots = ','.join('?' for _ in projects)
        now = int(time.time())
        with closing(sqlite3.connect(self.db.as_uri() + '?mode=ro', uri=True, timeout=.4)) as db:
            db.execute('PRAGMA trusted_schema=OFF')
            db.execute('BEGIN')
            if db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('sessions','agent_presence')").fetchone() != (2,):
                raise ValueError('invalid source')
            # The plans table has no authoritative project binding. Do not infer one.
            rows = db.execute(f'''SELECT cwd, started_at, ended_at FROM sessions
                WHERE cwd COLLATE BINARY IN ({slots}) AND typeof(started_at)='integer'
                ORDER BY started_at DESC LIMIT ?''', (*projects, limit)).fetchall()
            presence = db.execute(f'''SELECT cwd, last_heartbeat_at FROM agent_presence
                WHERE cwd COLLATE BINARY IN ({slots}) AND typeof(last_heartbeat_at)='integer'
                AND last_heartbeat_at BETWEEN ? AND ? ORDER BY last_heartbeat_at DESC LIMIT ?''',
                                  (*projects, now - 60, now, limit)).fetchall()
        recent = [dict(project=Path(cwd).name, started_at=start, open=end in (None, 0, ''))
                  for cwd, start, end in rows]
        return dict(ok=True, scoped=True, active_sessions=[r for r in recent if r['open']],
                    recent_sessions=recent, recent_plans=[], plans_available=False,
                    online_presence=[dict(project=Path(cwd).name, last_heartbeat_at=ts) for cwd, ts in presence])

    def handle(self, data, grant=None, key=None):
        # Only dispatch() is exposed over the socket. Limit the source before selecting any rows.
        projects = (grant.project,) if grant else self.projects
        reader = FreehandSessions(self.sessions.home, set(projects)) if grant else self.sessions
        if type(data) is not dict:
            raise ValueError
        op, sid = data.get('op'), data.get('sid')
        if op == 'tasks' and set(data) == {'op', 'limit'}:
            return self.tasks(data['limit'], projects)
        if op == 'sessions' and set(data) == {'op'}:
            if grant:
                row = reader.session_info(grant.sid)
                return [dict(row, can_rehearse='simulate' in grant.rights)]
            return reader.sessions()
        if not isinstance(sid, str) or not _SID.fullmatch(sid):
            raise ValueError
        if grant and op == 'receipt' and set(data) == {'op', 'sid', 'ref'}:
            reader.session_info(sid)
            return self.ledger.read(grant, data['ref'])
        if op == 'info' and set(data) == {'op', 'sid'}:
            return reader.session_info(sid)
        if op == 'history' and set(data) == {'op', 'sid', 'before'}:
            before = data['before']
            if type(before) is not int or not 0 <= before <= 2**31 - 1:
                raise ValueError
            result = reader.history(sid, before)
            current = reader.session_info(sid)
            if any(current[key] != result[key] for key in ('id', 'project', 'updated')):
                raise ValueError('session changed')
            return result
        if op not in ('prepare', 'simulate') or set(data) != {'op', 'sid', 'ref', 'text'}:
            raise ValueError
        text, ref = data['text'], data['ref']
        if (not isinstance(text, str) or not 1 <= len(text) <= 2000 or text.strip() != text
                or text.startswith(('/', '!')) or not isinstance(ref, str) or not re.fullmatch('[0-9a-f]{64}', ref)):
            raise ValueError
        if op == 'prepare':
            info = reader.session_info(sid)
            identity = (sid, info['project'], hashlib.sha256(text.encode()).digest())
            if grant:
                self.authority.check(key, grant.member, data)
            ref = (key, ref)
            if ref in self.used or len(self.used) >= 64:
                raise ValueError
            self.used.add(ref)
            self.pending[ref] = (clock() + 45, identity)
            return 'prepared'
        # One serial consumer. Never contact Freehand or retry a lost acknowledgement.
        deadline, original = self.pending.pop((key, ref), (0, None))
        info = reader.session_info(sid)
        identity = (sid, info['project'], hashlib.sha256(text.encode()).digest())
        if grant:
            self.authority.check(key, grant.member, data)
        if clock() >= deadline or identity != original:
            return 'rejected'
        if grant and not self.ledger.reserve(grant, ref):
            return 'rejected'
        return 'simulated'


def register_sources(root, selector, cleanup):
    # Each synthetic writer receives ONLY its own directory, never the Web view or ledger.
    private_folder(root)
    for role in ROLES:
        folder = root / role
        private_folder(folder)
        if any(folder.iterdir()):
            raise ValueError('dedicated evidence view required')
        path = folder / 'evidence.sock'
        listener = cleanup.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        listener.bind(str(path))
        cleanup.callback(path.unlink, missing_ok=True)
        path.chmod(0o600)
        listener.listen(2)
        selector.register(listener, selectors.EVENT_READ, role)


def ingest(broker, peer, deadline, role):
    with peer:
        try:
            if not same_user(peer):
                return
            packet = receive(peer, 1024)
            with broker.authority.lock:
                if clock() >= deadline:
                    return
                broker.authority.require_link()
                status = broker.ledger.record(role, packet)
        except (OSError, TypeError, ValueError, RecursionError, sqlite3.Error):
            status = 'rejected'
        try:
            peer.sendall(status.encode('ascii'))
        except OSError:
            pass  # a missing acknowledgement never replays a commit


def exchange(broker, peer, deadline):
    with peer:
        try:
            if not same_user(peer) or clock() >= deadline:
                return
            data = receive(peer, 16384)
            if clock() >= deadline:
                return
            payload = encode({'result': broker.dispatch(data)})
            if len(payload) <= 8 * 1024 * 1024 and clock() < deadline:
                peer.sendall(payload)
        except (OSError, ValueError, KeyError, TypeError, RecursionError, sqlite3.Error):
            pass


def check_heartbeat_root(root: Path):
    """Metadata only. Refuse mixed mounts and partial SQLite WAL sets before listening."""
    private_folder(root)
    view = root / 'view'
    private_folder(view)
    if (not os.statvfs(root).f_flag & os.ST_RDONLY or os.statvfs(view).f_flag & os.ST_RDONLY
            or any(view.iterdir())):
        raise ValueError('read-only root and empty writable view required')
    files = set(root.iterdir()) - {view}
    source = root / 'tasks.db'
    if files not in ({source}, {source, root / 'tasks.db-wal', root / 'tasks.db-shm'}):
        raise ValueError('unexpected heartbeat inputs')
    for path in files:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                or info.st_mode & 0o077 or not info.st_mode & stat.S_IRUSR
                or not os.statvfs(path).f_flag & os.ST_RDONLY):
            raise ValueError('private read-only source required')


def serve(root, projects, evidence=False, heartbeat_node=None, *, progress_window=False, progress_share=False, paired=False):
    progress_window = progress_window or progress_share or paired
    if progress_window and (evidence or heartbeat_node is not None):
        raise ValueError('progress mode cannot accept other sources')
    if heartbeat_node is not None:
        if evidence:
            raise ValueError('heartbeat cannot accept synthetic evidence')
        broker = Broker(root, projects, heartbeat_node=heartbeat_node)
        check_heartbeat_root(root)
    elif paired:
        from scripts.paired_progress import PairedBroker, check_mount
        check_mount(root)
        broker = PairedBroker(root, projects)
    elif progress_share:
        from scripts.progress_share import ShareBroker
        broker = ShareBroker(root, projects)
    elif progress_window:
        from scripts.progress_window import ProgressBroker
        broker = ProgressBroker(root, projects)
    else:
        private_folder(root / 'ledger')
        broker = Broker(root, projects, Ledger(root / 'ledger/simulations.db'))
    listen(broker, root, progress_window=progress_window, evidence=evidence, heartbeat_node=heartbeat_node)


def listen(broker, root, *, progress_window=False, evidence=False, heartbeat_node=None):
    folder = root / 'view'
    private_folder(folder)
    if any(folder.iterdir()):
        raise ValueError
    mode = 'heartbeat' if heartbeat_node else 'tasks'
    path = folder / f'{mode}-v2-{broker.generation}.sock'
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(4)
            deadline = clock() + (1800 if progress_window else 90)
            with selectors.DefaultSelector() as selector, ThreadPoolExecutor(max_workers=4) as pool, ExitStack() as cleanup:
                if evidence:
                    register_sources(root / 'evidence', selector, cleanup)
                cleanup.callback(broker.authority.disconnect)
                selector.register(listener, selectors.EVENT_READ)
                selector.register(sys.stdin, selectors.EVENT_READ)
                print('ready', flush=True)
                for _ in range(2048 if progress_window else 128):
                    until = min(deadline, broker.authority.until) if progress_window else deadline
                    ready = selector.select(max(0, until - clock()))
                    if not ready or clock() >= until:
                        break
                    for event, _ in ready:
                        if event.data in ROLES:
                            peer, _ = event.fileobj.accept()
                            pool.submit(ingest, broker, peer, deadline, event.data)
                        elif event.fileobj is listener:
                            peer, _ = listener.accept()
                            pool.submit(exchange, broker, peer, deadline)
                        else:
                            # Separate operator pipe/terminal, never an HTTP or socket instruction.
                            raw = sys.stdin.readline(4097)
                            if not raw or len(raw) > 4096 or not raw.endswith('\n'):
                                return
                            try:
                                from server.node_directory import _unique_object
                                print(broker.control(json.loads(raw, object_pairs_hook=_unique_object)), flush=True)
                            except (ValueError, TypeError, RecursionError, sqlite3.Error):
                                print('rejected', flush=True)
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--project', action='append', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--synthetic-evidence', action='store_true')
    mode.add_argument('--paired', action='store_true', help='single task with independent native login pairing')
    mode.add_argument('--progress-share', action='store_true', help='two-end invitation with local review')
    mode.add_argument('--progress-window', action='store_true', help='bounded status-only phone windows; no simulation')
    mode.add_argument('--heartbeat-node', help='one authorized heartbeat read only; no tasks, history or messages')
    args = parser.parse_args()
    os.umask(0o077)
    serve(args.root, set(args.project), args.synthetic_evidence, args.heartbeat_node, progress_window=args.progress_window,
          progress_share=args.progress_share, paired=args.paired)
