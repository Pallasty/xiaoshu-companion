"""Isolated synthetic broker and Web runtime; no personal sessions or daemon."""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess as sp
import sys
import sysconfig
import tempfile
import threading
import time

SID = '20261227-111111-abcdef'
OTHER = '20261227-111112-abcdef'


def seed(root):
    for sid, project in ((SID, '/demo'), (OTHER, '/demo-private')):
        directory = root / 'sessions' / sid
        (directory / 'log').mkdir(parents=True)
        (directory / 'session.json').write_text(json.dumps(dict(id=sid, cwd=project, interactive=True,
                                                                title='demo' if sid == SID else 'HIDDEN')))
        rows = [dict(kind='user', text='first'), dict(kind='assistant', text='token=HIDDEN'),
                dict(kind='tool', text='HIDDEN'), dict(kind='assistant', text='HIDDEN', context_only=True),
                dict(kind='user', text='HIDDEN'), dict(kind='rewind', users=1)]
        rows += [dict(kind='assistant', text=f'message {i}') for i in range(60)]
        (directory / 'log/journal.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with sqlite3.connect(root / 'tasks.db') as db:
        db.executescript('''CREATE TABLE sessions(id, runtime_id, cwd, started_at, ended_at, proc_pid);
            CREATE TABLE agent_presence(session_id, node, cwd, last_heartbeat_at);
            CREATE TABLE plans(title);
            INSERT INTO plans VALUES('HIDDEN_GLOBAL');
            INSERT INTO sessions VALUES('HIDDEN_ID','HIDDEN','/demo',100,NULL,12345);
            INSERT INTO sessions VALUES('off','HIDDEN','/demo-private',200,NULL,9999);
            INSERT INTO sessions VALUES('done','codex','/demo',99,100,NULL);''')
        now = int(time.time())
        db.executemany('INSERT INTO agent_presence VALUES (?,?,?,?)', [
            ('HIDDEN_ID', 'HIDDEN', '/demo', now), ('off', 'HIDDEN', '/demo-private', now),
            ('old', 'HIDDEN', '/demo', now - 61), ('future', 'HIDDEN', '/demo', now + 60)])


def web():
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    assert not any(Path(p).exists() for p in ('/home', '/fixture', '/run/user', '/root', '/Media', '/4TNVMe3'))
    assert not {'SSH_AUTH_SOCK', 'AGENT_BRIDGE_DB', 'XIAOSHU_FREEHAND_SEND'} & os.environ.keys()
    assert os.statvfs('/run/tasks').f_flag & os.ST_RDONLY
    sys.path[:0] = ['/app', '/packages']
    import tests.conftest
    import uvicorn
    from server import app as api

    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    port = sock.getsockname()[1]
    service = uvicorn.Server(uvicorn.Config(api.app, lifespan='on', access_log=False, log_level='error'))
    worker = threading.Thread(target=service.run, kwargs={'sockets': [sock]}, daemon=True)
    worker.start()
    grant = tests.conftest.parent_headers()

    def request(path, code=200, body=None, headers=grant):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=6)
        try:
            conn.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body),
                         {'Content-Type': 'application/json', **headers})
            response = conn.getresponse()
            raw = response.read()
            assert response.status == code, (code, response.status)
            if code == 200:
                assert response.getheader('Cache-Control') == 'no-store'
            assert not any(token in raw for token in (b'HIDDEN', b'/fixture', b'/demo', b'.sock', b'db_path'))
            return json.loads(raw)
        finally:
            conn.close()

    try:
        for _ in range(100):
            if service.started:
                break
            time.sleep(.05)
        assert service.started
        task = '/api/parent/node_tasks'
        sessions = '/api/parent/freehand/sessions'
        session = sessions + '/' + SID
        request(task, 403, headers={})
        request(task + '?member_id=mom', 403)
        snap = request(task)
        assert snap['ok'] and len(snap['active_sessions']) == len(snap['online_presence']) == 1
        assert not snap['plans_available'] and snap['recent_plans'] == []
        result = request(sessions)
        assert [row['id'] for row in result['sessions']] == [SID]
        assert result['can_rehearse'] and not result['can_send']
        request(sessions + '/' + OTHER, 404)
        assert request(session)['before'] == 2
        assert len(request(session + '?before=2')['messages']) == 2
        request('/api/parent/freehand/focus', body={'sid':SID})
        assert request(sessions)['focus'] == SID
        data = {'text':'synthetic'}
        request(session + '/message/prepare', 409, data)
        route = session + '/rehearsal'
        ticket = request(route + '/prepare', body=data)['ticket']
        approved = dict(data, ticket=ticket, confirm=True)
        request(route, 409, dict(approved, text='changed'))
        assert request(route, body=approved) == {'result':'simulated'}
        request(route, 409, approved)
        api.RUNTIME.store.set_setting('privacy_lock:dad', '1')
        request(task, 403)
        request(sessions, 403)
        api.RUNTIME.store.set_setting('privacy_lock:dad', '0')
        print('stop', flush=True)
        assert input() == 'stopped'
        assert not request(task)['ok']
        request(sessions, 503)
    finally:
        service.should_exit = True
        worker.join(6)
        assert not worker.is_alive()


def verify(root):
    from scripts.verify_router_boundary import sandbox, line
    seed(root)
    view = root / 'view'
    view.mkdir(mode=0o700)
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    base = sandbox() + ['--ro-bind', sysconfig.get_path('purelib'), '/packages',
                        '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'XIAOSHU_SKIP_WARMUP', '1']
    broker = base + ['--ro-bind', str(root), '/fixture', '--bind', str(view), '/fixture/view',
                     '/python/bin/python3', '-I', '-S', '-B', '-u', '-c',
                     "import runpy,sys;sys.path[:0]=['/app','/packages'];runpy.run_module('scripts.task_broker',run_name='__main__')",
                     '/fixture', '--project', '/demo']
    reader = base + ['--ro-bind', str(view), '/run/tasks', '--setenv', 'XIAOSHU_TASK_VIEW', '/run/tasks',
                     '/python/bin/python3', '-I', '-S', '-B', '-u', '/app/scripts/verify_task_boundary.py']
    with sp.Popen(broker, stdout=sp.PIPE, text=True) as child:
        try:
            assert line(child) == 'ready'
            with sp.Popen(reader, stdin=sp.PIPE, stdout=sp.PIPE, text=True) as app:
                try:
                    assert line(app) == 'stop'
                    child.terminate()
                    child.wait(5)
                    app.communicate('stopped\n', timeout=15)
                    assert app.returncode == 0
                finally:
                    if app.poll() is None:
                        app.kill()
        finally:
            if child.poll() is None:
                child.kill()
    assert before == {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    print('isolated HTTP: project-only tasks, history pages, focus, denied live send, simulated once, replay/lock denied, no fallback, unchanged sources')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    if Path(__file__) == Path('/app/scripts/verify_task_boundary.py') and sys.flags.isolated:
        web()
    else:
        argparse.ArgumentParser(description=__doc__).parse_args()
        with tempfile.TemporaryDirectory(dir='/tmp') as base:
            verify(Path(base))
