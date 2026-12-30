"""The operator report is a histogram, never a parent endpoint or a session listing."""
import json
import sqlite3
from contextlib import closing

import pytest

from scripts.heartbeat_audit import histogram


@pytest.fixture
def db():
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.execute('CREATE TABLE agent_presence(node, project, cwd, last_heartbeat_at, session_id, description)')
        yield conn


def test_scope_and_privacy(db):
    rows = [('local', 'demo', '/demo'), ('local', 'demo', '/elsewhere'), ('local', 'demo', None),
            ('local', 'other', '/demo'), ('local', '', '/demo'), ('local', 'other', '/private'),
            ('other', 'demo', '/demo'), ('local', 'demo2', '/demo2'), ('LOCAL', 'demo', '/demo')]
    db.executemany("INSERT INTO agent_presence VALUES(?,?,?,950,'PRIVATE','PRIVATE')", rows)
    statements, reads = [], set()
    db.set_trace_callback(statements.append)

    def policy(action, table, column, *_):
        if action == sqlite3.SQLITE_READ:
            reads.add((table, column))
            if table != 'agent_presence' or column not in {'node', 'project', 'cwd', 'last_heartbeat_at'}:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(policy)
    result = histogram(db, 'local', '/demo', 1000)
    assert len(statements) == 1 and len(reads) == 4
    assert result == {key: {'s0_60': 1} for key in
                      ['exact', 'cwd_missing', 'cwd_mismatch', 'project_missing', 'project_mismatch']}
    assert all(value not in json.dumps(result) for value in ('PRIVATE', 'demo', 'local', '950'))


def test_age_bands_and_absent(db):
    assert histogram(db, 'local', '/demo', 1000) == {}
    db.executemany("INSERT INTO agent_presence VALUES('local','demo','/demo',?,NULL,NULL)",
                   [(v,) for v in [1000, 940, 939, 880, 879, 1001, 0, None, '951']])
    assert histogram(db, 'local', '/demo', 1000) == {
        'exact': {'s0_60': 2, 's61_120': 2, 'older': 1, 'future': 1, 'invalid': 3}}
