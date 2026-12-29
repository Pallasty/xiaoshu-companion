"""Local decision for a pending simulation. No Web, SSH, or live operation mode."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

from server.router_executor import private_folder, reference

OPERATION = 'simulate-reboot'
TARGET = 'internet-router'
WINDOW_NS = 45_000_000_000


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def initialize(db):
    db.execute('''CREATE TABLE IF NOT EXISTS approval (
        id INTEGER PRIMARY KEY CHECK (id=1), boot TEXT, generation TEXT, request TEXT,
        operation TEXT, target TEXT, deadline INTEGER, state TEXT)''')
    with db:
        db.execute('DELETE FROM approval')  # a crashed generation never carries forward


def propose(db, generation, request, deadline):
    with db:
        db.execute('INSERT INTO approval VALUES (1,?,?,?,?,?,?,?)',
                   (boot_id(), generation, request, OPERATION, TARGET, deadline, 'pending'))


def decide(root, action, code):
    """Only this trusted, local code path can move a proposal into approved state."""
    private_folder(root)
    path = root / 'rehearsal.db'
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600 or action not in ('approve', 'revoke')):
        return False
    with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=1)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('''SELECT generation, request, deadline, state FROM approval
                            WHERE id=1 AND boot=? AND operation=? AND target=?''',
                         (boot_id(), OPERATION, TARGET)).fetchone()
        if not row:
            return False
        generation, request, deadline, state = row
        if (not all(isinstance(v, str) and re.fullmatch('[0-9a-f]{32}', v) for v in (generation, request))
                or not (root / 'view' / f'v2-{generation}.sock').is_socket()
                or code != reference(generation, request) or type(deadline) is not int
                or not 0 < deadline - now() <= WINDOW_NS):
            return False
        if action == 'approve' and state == 'pending':
            new = 'approved'
        elif action == 'revoke' and state in ('pending', 'approved'):
            new = 'revoked'
        else:
            return False
        db.execute('UPDATE approval SET state=? WHERE id=1', (new,))
        return True


def consume(db, generation, request, deadline):
    """Recheck the executor's own facts and reserve cooldown in the same transaction."""
    with db:
        db.execute('BEGIN IMMEDIATE')
        boot = boot_id()
        start = now()
        if not 0 < deadline - start <= WINDOW_NS:
            return False
        result = db.execute('''UPDATE approval SET state='consumed' WHERE id=1 AND state='approved'
            AND boot=? AND generation=? AND request=? AND operation=? AND target=? AND deadline=?''',
                            (boot, generation, request, OPERATION, TARGET, deadline))
        if result.rowcount != 1:
            return False
        db.execute('INSERT OR REPLACE INTO cooldown VALUES(1, ?, ?)', (boot, start))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('action', choices=('approve', 'revoke'))
    args = parser.parse_args()
    os.umask(0o077)
    try:
        verb = '批准' if args.action == 'approve' else '撤销'
        code = input(f'{verb}本次 Internet 路由器重启演练（不会重启）。输入家长页面的 12 位核对码：')
        if decide(args.root, args.action, code):
            print('演练已' + verb)
            return 0
    except (EOFError, OSError, RuntimeError, ValueError, sqlite3.Error):
        pass
    print('未更改授权')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
