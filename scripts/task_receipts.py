"""Bounded synthetic evidence ledger. No messages, commands or real delivery."""
import hashlib
import json
import re
import secrets
import sqlite3
from threading import RLock

TASK = 'fixture-peak-v1'
TARGET = 'synthetic-node'
SAMPLES = (12, 27, 8)
ROLES = ('queue', 'worker', 'verifier')
FIELDS = {'ref', 'target', 'task', 'run', 'sequence', 'event'}
RULES = {
    ('not_sent', 'queue', 'accepted'): 'accepted',
    ('accepted', 'queue', 'queued'): 'queued',
    ('accepted', 'worker', 'started'): 'started',
    ('queued', 'worker', 'started'): 'started',
    ('not_sent', 'queue', 'cancelled'): 'cancelled',
    ('accepted', 'queue', 'cancelled'): 'cancelled',
    ('queued', 'queue', 'cancelled'): 'cancelled',
    ('started', 'worker', 'cancelled'): 'cancelled',
}


def advance(binding, previous, reported, seq, source, packet):
    """Source comes from a dedicated ingress, never a field in the packet."""
    if (type(packet) is not dict or any(packet.get(k) != v for k, v in binding.items())
            or type(packet.get('sequence')) is not int or packet['sequence'] != seq
            or not isinstance(packet.get('event'), str) or source not in ROLES):
        raise ValueError('unbound event')
    transition = (previous, source, packet['event'])
    if transition in RULES and set(packet) == FIELDS:
        return RULES[transition], reported
    peak = packet.get('peak')
    if transition == ('started', 'worker', 'exited'):
        code = packet.get('code')
        if type(code) is not int or not 0 <= code <= 255:
            raise ValueError('invalid exit')
        if code and set(packet) == FIELDS | {'code'}:
            return 'failed', None
        if (code == 0 and set(packet) == FIELDS | {'code', 'peak'}
                and type(peak) is int and 0 <= peak <= 100):
            return 'awaiting_verification', peak
    if (transition == ('awaiting_verification', 'verifier', 'checked') and set(packet) == FIELDS | {'peak'}
            and type(peak) is int and 0 <= peak <= 100):
        return ('completed' if reported == peak == max(SAMPLES) else 'verification_failed'), reported
    raise ValueError('unsupported transition')


class Ledger:
    def __init__(self, path=':memory:'):
        self.lock = RLock()
        self.db = sqlite3.connect(path, timeout=1, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS simulations (id TEXT PRIMARY KEY, owner TEXT, seq INTEGER, state TEXT);
            CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, run TEXT UNIQUE, target TEXT, task TEXT);
            CREATE TABLE IF NOT EXISTS evidence (id TEXT, seq INTEGER, source TEXT, packet TEXT,
                                                PRIMARY KEY(id,seq));
        ''')

    @staticmethod
    def owner(grant):
        return hashlib.sha256(json.dumps([grant.member, grant.project, grant.sid]).encode()).hexdigest()

    def reserve(self, grant, ref):
        if not isinstance(ref, str) or not re.fullmatch('[a-f0-9]{64}', ref):
            raise ValueError
        with self.lock, self.db:
            added = self.db.execute('INSERT OR IGNORE INTO simulations VALUES(?,?,0,?)',
                                    (ref, self.owner(grant), 'not_sent')).rowcount
            if added:
                self.db.execute('INSERT INTO runs VALUES(?,?,?,?)', (ref, secrets.token_hex(16), TARGET, TASK))
            return bool(added)

    def binding(self, ref):
        with self.lock:
            row = self.db.execute('SELECT run,target,task FROM runs WHERE id=?', (ref,)).fetchone()
        if (not row or row[1:] != (TARGET, TASK) or not isinstance(row[0], str)
                or not re.fullmatch('[a-f0-9]{32}', row[0])):
            raise ValueError('no reviewed run')
        return dict(ref=ref, run=row[0], target=TARGET, task=TASK)

    def _replay(self, ref, seq, state):
        binding = self.binding(ref)
        rows = self.db.execute('SELECT seq,source,packet FROM evidence WHERE id=? ORDER BY seq LIMIT 6',
                               (ref,)).fetchall()
        if type(seq) is not int or not 0 <= seq <= 5 or seq != len(rows):
            raise ValueError('incomplete evidence')
        previous, peak = 'not_sent', None
        for index, (number, source, raw) in enumerate(rows, 1):
            if number != index or not isinstance(raw, str) or len(raw) > 1024:
                raise ValueError('invalid evidence')
            packet = json.loads(raw)
            if json.dumps(packet, sort_keys=True) != raw:
                raise ValueError('noncanonical packet')
            previous, peak = advance(binding, previous, peak, index, source, packet)
        if previous != state:
            raise ValueError('state mismatch')
        return binding, peak, rows

    def read(self, grant, ref):
        if not isinstance(ref, str) or (ref != 'latest' and not re.fullmatch('[a-f0-9]{64}', ref)):
            raise ValueError
        result = dict(simulated=True, delivery='not_sent', sequence=None, state='unknown', verified=False)
        with self.lock, self.db:
            if ref == 'latest':
                row = self.db.execute('SELECT id,seq,state FROM simulations WHERE owner=? ORDER BY rowid DESC LIMIT 1',
                                      (self.owner(grant),)).fetchone()
                if not row:
                    return dict(result, empty=True)
            else:
                row = self.db.execute('SELECT id,seq,state FROM simulations WHERE id=? AND owner=?',
                                      (ref, self.owner(grant))).fetchone()
            if not row:
                return result
            operation, seq, state = row
            try:
                _, _, rows = self._replay(operation, seq, state)
            except (ValueError, TypeError, RecursionError):
                return result  # legacy rows, gaps and unsubstantiated terminal states
            if ref == 'latest':
                result['operation'] = operation
            return dict(result, sequence=seq, state=state, verified=state == 'completed',
                        source=rows[-1][1] if rows else 'ledger')

    def record(self, source, packet):
        if type(packet) is not dict or not isinstance(packet.get('ref'), str) or source not in ROLES:
            raise ValueError
        ref = packet['ref']
        with self.lock, self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row = self.db.execute('SELECT seq,state FROM simulations WHERE id=?', (ref,)).fetchone()
            if not row:
                raise ValueError
            seq, state = row
            binding, peak, rows = self._replay(ref, seq, state)
            raw = json.dumps(packet, sort_keys=True)
            if rows and rows[-1] == (seq, source, raw):
                return 'duplicate'
            new, _ = advance(binding, state, peak, seq + 1, source, packet)
            self.db.execute('INSERT INTO evidence VALUES(?,?,?,?)', (ref, seq + 1, source, raw))
            self.db.execute('UPDATE simulations SET seq=?,state=? WHERE id=?', (seq + 1, new, ref))
            return 'recorded'
