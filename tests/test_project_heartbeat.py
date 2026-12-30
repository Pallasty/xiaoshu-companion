"""One parent, one approved read. No real agent sessions or account data."""
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
import time

import pytest

from scripts.task_broker import Broker
from server.task_broker import credentials, fingerprint


@pytest.fixture
def trial(tmp_path):
    now = int(time.time())
    db = tmp_path / 'tasks.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE agent_presence(node, project, cwd, last_heartbeat_at, description)')
        conn.executemany('INSERT INTO agent_presence VALUES(?,?,?,?,?)', [
            ('linux', 'demo', '/demo', now - 15, 'PRIVATE'),
            ('other', 'demo', '/demo', now, 'PRIVATE'),
            ('linux', 'demo', '/other/demo', now, 'PRIVATE'),
            ('linux', 'other', '/demo', now, 'PRIVATE')])
    broker = Broker(tmp_path, {'/demo'}, heartbeat_node='linux')
    auth = credentials('dad', 'grant', broker.generation)
    approval = dict(op='approve', member='dad', ttl=15, rights=['heartbeat'], project='/demo', node='linux',
                    reference=fingerprint(auth['proof'], broker.generation))
    return broker, dict(op='heartbeat', **auth), approval, now


def test_scope_and_single_read(trial):
    broker, packet, decision, now = trial
    with pytest.raises(ValueError):
        broker.dispatch(packet)
    for change in [dict(node='other'), dict(project='/other/demo'), dict(sid='session'),
                   dict(rights=['tasks']), dict(rights=['heartbeat', 'sessions'])]:
        with pytest.raises(ValueError):
            broker.control({**decision, **change})
    assert broker.control(decision) == 'approved'
    for change in [dict(member='mom'), dict(node='other'), dict(op='tasks', limit=1), dict(op='sessions')]:
        with pytest.raises(ValueError):
            broker.dispatch({**packet, **change})
    assert broker.dispatch(packet) == {'heartbeat': now - 15}
    with pytest.raises(ValueError):
        broker.dispatch(packet)


@pytest.mark.parametrize('value', [None, 'bad', -1, 0, 61, -100])
def test_non_evidence_is_unknown(trial, value):
    broker, packet, decision, now = trial
    with sqlite3.connect(broker.db) as conn:
        if value is None:
            conn.execute('DELETE FROM agent_presence')
        else:
            conn.execute('UPDATE agent_presence SET last_heartbeat_at=?',
                         (now - value if type(value) is int and value else value,))
    broker.control(decision)
    assert broker.dispatch(packet) == {'heartbeat': None}


def test_consume_before_read_and_recheck_revocation(trial, monkeypatch):
    broker, packet, decision, _ = trial
    broker.control(decision)
    entered, release = threading.Event(), threading.Event()
    original = sqlite3.connect

    def pause(*args, **kwargs):
        assert 'mode=ro' in args[0]
        entered.set()
        assert release.wait(4)
        return original(*args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        read = pool.submit(broker.dispatch, packet)
        assert entered.wait(3)
        with pytest.raises(ValueError):
            broker.dispatch(packet)
        broker.control({'op': 'revoke', 'reference': decision['reference']})
        release.set()
        with pytest.raises(ValueError):
            read.result()


def test_failed_read_spends_only_approval(trial):
    broker, packet, decision, _ = trial
    broker.control(decision)
    with pytest.raises(ValueError):
        broker.control(dict(decision, member='mom', reference='b' * 64))
    broker.db.unlink()
    with pytest.raises(OSError):
        broker.dispatch(packet)
    assert not broker.db.exists()
    with pytest.raises(ValueError):
        broker.dispatch(packet)


def test_expiry_and_incompatible_modes(trial, monkeypatch):
    broker, packet, decision, _ = trial
    clock = [broker.authority.clock()]
    monkeypatch.setattr(broker.authority, 'clock', lambda: clock[0])
    broker.control(decision)
    clock[0] += decision['ttl']
    with pytest.raises(ValueError):
        broker.dispatch(packet)
    root = broker.db.parent
    with pytest.raises(ValueError):
        Broker(root, {'/demo', '/other'}, heartbeat_node='linux')
    with pytest.raises(ValueError):
        Broker(root, {'/demo'}).control(decision)
    assert broker.sessions is broker.ledger is None


@pytest.mark.parametrize('age, fresh', [(0, True), (60, True), (61, False), (-1, False)])
def test_window_at_fixed_time(trial, monkeypatch, age, fresh):
    broker, packet, decision, now = trial
    with sqlite3.connect(broker.db) as conn:
        conn.execute('UPDATE agent_presence SET last_heartbeat_at=?', (now - age,))
    monkeypatch.setattr(time, 'time', lambda: now)
    broker.control(decision)
    assert broker.dispatch(packet) == {'heartbeat': now - age if fresh else None}


@pytest.fixture
def candidate_root(tmp_path):
    root = tmp_path / 'candidate'
    root.mkdir(mode=0o700)
    (root / 'view').mkdir(mode=0o700)
    for suffix in ('', '-wal', '-shm'):
        f = root / ('tasks.db' + suffix)
        f.write_bytes(b'not opened during preflight')
        f.chmod(0o600)
    return root


@pytest.mark.parametrize('bad', ['extra', 'writable_sidecar', 'missing_wal', 'link', 'hardlink',
                                 'socket_leftover', 'view_readonly', 'broad', 'source_writable', 'none', 'standalone'])
def test_heartbeat_preflight(candidate_root, monkeypatch, bad):
    import os
    from types import SimpleNamespace
    from scripts.task_broker import check_heartbeat_root
    root = candidate_root
    view = root / 'view'
    wal = root / 'tasks.db-wal'
    shm = root / 'tasks.db-shm'
    writable = {view}
    if bad == 'extra':
        (root / 'sessions').mkdir()
    elif bad == 'writable_sidecar':
        writable.add(shm)
    elif bad == 'missing_wal':
        wal.unlink()
    elif bad == 'link':
        wal.unlink()
        wal.symlink_to(shm)
    elif bad == 'hardlink':
        wal.unlink()
        wal.hardlink_to(shm)
    elif bad == 'socket_leftover':
        (view / 'old.sock').touch()
    elif bad == 'view_readonly':
        writable.clear()
    elif bad == 'broad':
        wal.chmod(0o644)
    elif bad == 'source_writable':
        writable.add(root / 'tasks.db')
    monkeypatch.setattr(os, 'statvfs', lambda path: SimpleNamespace(f_flag=0 if path in writable else os.ST_RDONLY))
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('preflight must not read a heartbeat'))
    if bad == 'standalone':
        wal.unlink()
        shm.unlink()
    if bad in ('none', 'standalone'):
        check_heartbeat_root(root)
    else:
        with pytest.raises(ValueError):
            check_heartbeat_root(root)
