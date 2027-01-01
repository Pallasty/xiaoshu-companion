"""Copied only into verify_task_backport's disposable pytest tree."""
import os
from pathlib import Path
import socket
import sqlite3
import time

import pytest

# Check isolation before importing the temporary server or allocating data.
PHASE = os.environ.get('PHASE')
OWNER = os.environ.get('OWNER_TEST') == '1'
if (PHASE not in ('baseline', 'candidate', 'rollback') or Path.cwd() != Path('/app')
        or os.environ.get('HOME') != '/tmp' or {n for _, n in socket.if_nameindex()} != {'lo'}
        or not os.statvfs('/app').f_flag & os.ST_RDONLY):
    raise RuntimeError('requires isolated transition runner')

from server import app as api, parent_workspace  # noqa: E402
from server.household_store import HouseholdStore  # noqa: E402
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: E402,F401


TASK = '/api/parent/node_tasks?member_id=dad&limit=8'


def test_transition(env, monkeypatch):
    store = HouseholdStore(Path('/fixture/household.db'))
    prior = {'baseline': '', 'candidate': 'baseline', 'rollback': 'candidate'}[PHASE]
    assert store.get_setting('fixture_phase') == prior
    store.set_setting('fixture_phase', PHASE)
    monkeypatch.setattr(env.rt, 'store', store)
    db = Path('/fixture/synthetic.db')
    if PHASE == 'baseline':
        with sqlite3.connect(db) as conn:
            conn.executescript('''
                CREATE TABLE sessions(id,runtime_id,cwd,started_at,ended_at,exit_code,proc_pid);
                CREATE TABLE plans(plan_id,title,steps_json,updated_at);
                CREATE TABLE agent_presence(session_id,name,node,project,role,cwd,last_heartbeat_at);
                INSERT INTO sessions VALUES ('s','demo','/demo',1,NULL,NULL,123);
                INSERT INTO plans VALUES ('p','demo','[]',1);
                INSERT INTO agent_presence VALUES ('s','demo','node','demo','agent','/demo',1);
            ''')
    monkeypatch.setattr(parent_workspace, 'DEFAULT_AB_STATE_DB', db)
    before = db.read_bytes()
    client = env.client
    page = client.get('/')
    js = Path('web/app.js')
    path = f'/static/app.js?v={int(js.stat().st_mtime)}'
    assert page.status_code == 200 and f'src="{path}"' in page.text and 'refreshNodeTasksBtn' in page.text
    if PHASE == 'baseline':
        store.set_setting('fixture_asset', path)
    else:
        assert (path == store.get_setting('fixture_asset')) == (PHASE == 'rollback')
    asset = client.get(path)
    assert asset.content == js.read_bytes() and 'no-cache' in asset.headers['cache-control']
    marker = 'owner-v1' if OWNER else 'function heartbeatAge('
    assert (marker in asset.text) == (PHASE == 'candidate')
    assert client.get(TASK).status_code == 403
    token, headers = admin(env)
    if OWNER and PHASE == 'candidate':
        assert client.get(TASK, headers=headers).status_code == 403
        assert client.get(TASK + '&summary=owner-v1', headers=headers).status_code == 409
    else:
        start = int(time.time())
        result = client.get(TASK, headers=headers)
        assert result.status_code == 200 and result.headers['cache-control'] == 'no-store'
        data = result.json()
        assert data['ok'] and data['active_sessions'][0]['id'] == 's'
        assert data['recent_plans'][0]['plan_id'] == 'p' and data['online_presence'][0]['last_heartbeat_at'] == 1
        if PHASE == 'candidate':
            assert start <= data['checked_at'] <= int(time.time()) and 'db_path' not in data
        else:
            assert 'checked_at' not in data
    env.rt.revoke_advanced_token(token)
    assert client.get(TASK, headers=headers).status_code == 403
    assert db.read_bytes() == before
    with sqlite3.connect('/fixture/household.db') as conn:
        assert conn.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        assert not conn.execute('PRAGMA foreign_key_check').fetchall()


@pytest.mark.parametrize('case', ['other_member', 'relock', 'unavailable'])
def test_candidate_guards(env, monkeypatch, case):
    if PHASE != 'candidate' or OWNER:
        pytest.skip('B36 only; B37 uses separate owner guards')
    token, headers = admin(env)
    calls = []

    def query(**kwargs):
        calls.append(kwargs)
        if case == 'relock':
            env.rt.revoke_advanced_token(token)
        return {'ok': case != 'unavailable', 'error': 'PRIVATE'}

    monkeypatch.setattr(api, 'query_node_tasks', query)
    result = env.client.get(TASK.replace('dad', 'mom') if case == 'other_member' else TASK, headers=headers)
    assert calls == ([] if case == 'other_member' else [{'limit': 8}])
    assert result.status_code == (200 if case == 'unavailable' else 403)
    assert result.json()['ok'] is False and 'PRIVATE' not in result.text and 'checked_at' not in result.json()
