"""Manually arm one local rehearsal. Intentionally no live mode or SSH backend."""
import argparse
import fcntl
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import time

from server.router_executor import frame, private_folder, receive, same_user


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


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
            boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            last = db.execute('SELECT boot, start FROM cooldown WHERE id=1').fetchone()
            if last:
                elapsed = now() - last[1] if last[0] == boot else now()
                if elapsed < 300_000_000_000:
                    return False
            path = view / (secrets.token_hex(16) + '.sock')
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
                listener.bind(str(path))
                try:
                    path.chmod(0o600)
                    listener.settimeout(45)
                    listener.listen(1)
                    deadline = now() + 45_000_000_000
                    print('ready', flush=True)
                    peer, _ = listener.accept()
                    with peer:
                        peer.settimeout(1)
                        if not same_user(peer) or not receive(peer, frame(path)) or now() >= deadline:
                            return False
                        with db:
                            db.execute('INSERT OR REPLACE INTO cooldown VALUES(1, ?, ?)', (boot, now()))
                        # Reserve durably before dispatch. Lost acknowledgement never retries.
                        peer.send(b'simulated')
                        return True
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
