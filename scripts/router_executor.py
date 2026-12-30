"""Manually arm one local rehearsal. Intentionally no live mode or SSH backend."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3

from server.router_executor import frame, generation, private_folder, receive, same_user
from . import router_approval as approval
from .router_approval import now


def accept(listener, deadline):
    listener.settimeout(max(0, deadline - now()) / 1e9)
    peer, _ = listener.accept()
    peer.settimeout(1)
    return peer


def run_once(listener, path, db):
    deadline = now() + approval.WINDOW_NS
    print('ready', flush=True)
    with accept(listener, deadline) as peer:
        packet = receive(peer, 80)
        match = re.fullmatch(re.escape(frame(path, 'propose', '')) + rb'([0-9a-f]{32})', packet)
        if not same_user(peer) or not match or now() >= deadline:
            return False
        request = match[1].decode('ascii')
        approval.propose(db, generation(path), request, deadline)
        peer.send(b'pending')
    with accept(listener, deadline) as peer:
        if not same_user(peer) or receive(peer, 80) != frame(path, 'simulate', request):
            return False
        if not approval.consume(db, generation(path), request, deadline):
            peer.send(b'rejected')
            return False
        peer.send(b'simulated')  # lost acknowledgement does not undo consumption
        return True


def serve(root: Path) -> bool:
    view = root / 'view'
    private_folder(root)
    private_folder(view)
    # Serialize arming and reservation, including across simultaneous launches.
    with (root / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(view.iterdir()):
            return False
        db = sqlite3.connect(root / 'rehearsal.db', timeout=1)
        try:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS cooldown (id INTEGER PRIMARY KEY, boot TEXT, start INTEGER)')
            boot = approval.boot_id()
            last = db.execute('SELECT boot, start FROM cooldown WHERE id=1').fetchone()
            if last:
                elapsed = now() - last[1] if last[0] == boot else now()
                if elapsed < 300_000_000_000:
                    return False
            approval.initialize(db)
            path = view / ('v2-' + secrets.token_hex(16) + '.sock')
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
                listener.bind(str(path))
                try:
                    path.chmod(0o600)
                    listener.listen(1)
                    return run_once(listener, path, db)
                finally:
                    path.unlink(missing_ok=True)
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        return 0 if serve(args.root) else 1
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
