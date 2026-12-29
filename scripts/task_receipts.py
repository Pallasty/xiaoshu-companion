"""Synthetic lifecycle evidence only. No message text, delivery or retry mechanism."""
import hashlib
import json
import re
import sqlite3
from threading import RLock

NEXT = {'not_sent': {'accepted', 'cancelled'}, 'accepted': {'queued', 'started', 'failed', 'cancelled'},
        'queued': {'started', 'failed', 'cancelled'}, 'started': {'completed', 'failed', 'cancelled'}}


class Ledger:
    def __init__(self, path=':memory:'):
        self.lock = RLock()
        self.db = sqlite3.connect(path, timeout=1, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS simulations (id TEXT PRIMARY KEY, owner TEXT, seq INTEGER, state TEXT)')

    @staticmethod
    def owner(grant):
        return hashlib.sha256(json.dumps([grant.member, grant.project, grant.sid]).encode()).hexdigest()

    def reserve(self, grant, ref):
        with self.lock, self.db:
            return self.db.execute('INSERT OR IGNORE INTO simulations VALUES(?,?,0,?)',
                                   (ref, self.owner(grant), 'not_sent')).rowcount == 1

    def read(self, grant, ref):
        if ref == 'latest':
            # Append-only rows. Late state updates never promote an older operation.
            with self.lock:
                latest = self.db.execute('SELECT id FROM simulations WHERE owner=? ORDER BY rowid DESC LIMIT 1',
                                         (self.owner(grant),)).fetchone()
                if not latest:
                    return dict(simulated=True, delivery='not_sent', sequence=None, state='unknown', empty=True)
                operation, = latest
                if not isinstance(operation, str) or not re.fullmatch('[a-f0-9]{64}', operation):
                    raise ValueError
                return dict(self.read(grant, operation), operation=operation)
        if not isinstance(ref, str) or not re.fullmatch('[a-f0-9]{64}', ref):
            raise ValueError
        with self.lock:
            row = self.db.execute('SELECT seq,state FROM simulations WHERE id=? AND owner=?',
                                  (ref, self.owner(grant))).fetchone()
        seq, state = row or (None, 'unknown')
        return dict(simulated=True, delivery='not_sent', sequence=seq, state=state)

    def record(self, ref, sequence, state):
        if type(sequence) is not int or not isinstance(state, str):
            raise ValueError
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row = self.db.execute('SELECT seq,state FROM simulations WHERE id=?', (ref,)).fetchone()
            if not row:
                raise ValueError
            if row == (sequence, state):
                return 'duplicate'
            if sequence != row[0] + 1 or state not in NEXT.get(row[1], ()):
                raise ValueError
            self.db.execute('UPDATE simulations SET seq=?,state=? WHERE id=?', (sequence, state, ref))
            return 'recorded'
