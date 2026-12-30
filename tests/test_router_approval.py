"""A second process must consent to exactly one offline rehearsal."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import socket
import sqlite3
import subprocess
import sys

import pytest

from server import router_executor as client
from tests.test_router_executor import armed, folders  # noqa: F401

REQUEST = '0123456789abcdef0123456789abcdef'
OTHER = 'fedcba9876543210fedcba9876543210'


def decide(root, action, request):
    path = next((root / 'view').iterdir(), None)
    reference = client.reference(client.generation(path), request) if path else '0' * 12
    cmd = [sys.executable, '-B', '-m', 'scripts.router_approval', str(root), action]
    result = subprocess.run(cmd, input=reference + '\n', text=True, timeout=4,
                            capture_output=True, env={'PATH': '/usr/bin:/bin'})
    assert reference not in result.stdout + result.stderr
    return result.returncode == 0


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(client, 'require_mount', lambda view: None)


def test_socket_alone_cannot_authorize(folders):
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        assert client.submit(path, REQUEST) == 'rejected'
        assert proc.wait(3) != 0
    with armed(folders):
        assert not decide(folders.parent, 'approve', REQUEST)


def test_revoke_is_terminal_and_old_approval_cannot_follow_restart(folders):
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        assert not decide(folders.parent, 'approve', OTHER)
        assert decide(folders.parent, 'approve', REQUEST)
        assert not decide(folders.parent, 'approve', REQUEST)
        assert decide(folders.parent, 'revoke', REQUEST)
        assert not decide(folders.parent, 'approve', REQUEST)
        assert client.submit(path, REQUEST) == 'rejected'
        assert proc.wait(3) != 0
    with armed(folders) as proc:
        new = client.endpoint(folders)
        assert new != path and client.propose(new, REQUEST)
        assert client.submit(new, REQUEST) == 'rejected'
        assert proc.wait(3) != 0


def test_concurrent_approvals_and_single_consumption(folders):
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: decide(folders.parent, 'approve', REQUEST), range(2)))
        assert sorted(results) == [False, True]
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(lambda _: client.submit(path, REQUEST), range(2)))
        assert replies.count('simulated') == 1 and proc.wait(3) == 0
        assert not decide(folders.parent, 'revoke', REQUEST)
        assert not decide(folders.parent, 'approve', REQUEST)


@pytest.mark.parametrize('column,value', [('operation', 'reboot'), ('target', 'other'), ('boot', 'old'),
                                           ('generation', OTHER), ('deadline', 0), ('request', OTHER)])
def test_invalid_private_binding_never_reserves_cooldown(folders, column, value):
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        assert decide(folders.parent, 'approve', REQUEST)
        with closing(sqlite3.connect(folders.parent / 'rehearsal.db')) as db:
            db.execute(f'UPDATE approval SET {column}=?', (value,))
            db.commit()
            assert client.submit(path, REQUEST) != 'simulated'
            assert proc.wait(3) != 0
            assert not db.execute('SELECT * FROM cooldown').fetchall()


@pytest.mark.parametrize('wrong', [b'approve', b'revoke', b'simulate-v1:obsolete', b'x' * 1000])
def test_control_messages_never_accepted_from_web(folders, wrong):
    with armed(folders) as proc, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        peer.connect(str(path))
        peer.send(wrong)
        assert proc.wait(3) != 0


def test_approved_request_cannot_be_substituted(folders):
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        assert decide(folders.parent, 'approve', REQUEST)
        assert client.submit(path, OTHER) != 'simulated'
        assert proc.wait(3) != 0
    with armed(folders):
        assert not decide(folders.parent, 'approve', REQUEST)


def test_revoke_and_consume_are_serialized(folders):
    from threading import Barrier
    from scripts import router_approval as approval
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        assert decide(folders.parent, 'approve', REQUEST)
        code = client.reference(client.generation(path), REQUEST)
        start = Barrier(2, timeout=3)

        def revoke():
            start.wait()
            return approval.decide(folders.parent, 'revoke', code)

        with ThreadPoolExecutor(max_workers=1) as pool:
            revoked = pool.submit(revoke)
            start.wait()
            result = client.submit(path, REQUEST)
            assert (revoked.result(), result) in ((True, 'rejected'), (False, 'simulated'))
        assert proc.wait(3) == (0 if result == 'simulated' else 1)


def test_deadline_cannot_be_extended_by_waiting_for_decision(folders, monkeypatch):
    from scripts import router_approval as approval
    with armed(folders) as proc:
        path = client.endpoint(folders)
        assert client.propose(path, REQUEST)
        with closing(sqlite3.connect(folders.parent / 'rehearsal.db')) as db:
            deadline, = db.execute('SELECT deadline FROM approval').fetchone()
        monkeypatch.setattr(approval, 'now', lambda: deadline)
        code = client.reference(client.generation(path), REQUEST)
        assert not approval.decide(folders.parent, 'approve', code)
        assert client.submit(path, REQUEST) == 'rejected'
        assert proc.wait(3) != 0
