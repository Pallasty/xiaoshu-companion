"""Isolated synthetic broker and Web runtime; no personal sessions or daemon."""
import argparse
from contextlib import closing
import http.client
import json
import os
import re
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


def check_parent_entry(port, *, coexist=False):
    """Use the candidate's own page and versioned asset, not a client injected from checkout."""
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        conn.request('GET', '/')
        page = conn.getresponse()
        html = page.read().decode()
        assert page.status == 200 and 'no-store' in page.getheader('Cache-Control', '')
        assert 'id="fhOpen"' in html and 'id="fhHeartbeat"' in html
        assert ('id="hbOpen" hidden' in html) == (not coexist)
        assert 'id="hbOpen"' in html
        url, = re.findall(r'src="(/static/home-operations\.js\?v=[\w.-]+)"', html)
        conn.request('GET', url)
        asset = conn.getresponse()
        script = asset.read()
        assert asset.status == 200 and script == Path('/app/web/home-operations.js').read_bytes()
        assert b'/api/parent/freehand/heartbeat' in script and b'/api/parent/freehand/binding' in script
    finally:
        conn.close()


def web(crash=False, heartbeat=False, coexist=False):
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    assert not any(Path(p).exists() for p in ('/home', '/fixture', '/run/user', '/root', '/Media', '/4TNVMe3'))
    assert not {'SSH_AUTH_SOCK', 'AGENT_BRIDGE_DB', 'XIAOSHU_FREEHAND_SEND'} & os.environ.keys()
    assert os.statvfs('/run/tasks').f_flag & os.ST_RDONLY
    assert not Path('/run/source').exists() and not Path('/run/evidence').exists()
    prefix = 'heartbeat-v2-' if heartbeat else 'tasks-v2-'
    assert all(p.name.startswith(prefix) for p in Path('/run/tasks').iterdir())
    sys.path[:0] = ['/app', '/packages']
    import tests.conftest
    import asyncio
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
        broker = api.RUNTIME.freehand_sessions
        first = grant['X-Advanced-Token']
        alternate = tests.conftest.parent_headers()
        second = alternate['X-Advanced-Token']
        request(sessions, 503)
        assert not request(task)['ok']

        def decision(headers):
            binding = request('/api/parent/freehand/binding', headers=headers)
            assert binding['independent'] and binding['member'] == 'dad'
            assert binding['reference'] not in (first, second)
            print(binding['reference'], flush=True)
            assert input() == 'approved'

        if coexist:
            assert os.statvfs('/run/heartbeat').f_flag & os.ST_RDONLY
            from scripts.verify_heartbeat_coexistence import coexistence
            check_parent_entry(port, coexist=True)
            return coexistence(request, api, grant, decision)
        if heartbeat:
            from types import SimpleNamespace
            check_parent_entry(port)
            url = '/api/parent/freehand/heartbeat'
            request('/api/parent/freehand/binding', 403, headers={})
            info = request('/api/parent/freehand/binding')
            assert info['heartbeat_only'] is True
            proof = {'reference': info['reference']}
            request(url, 405)
            request(url, 403, proof, headers={})
            request(url, 409, proof, headers=alternate)
            request(url, 409, dict(proof, node='other'))
            request(url, 503, proof)
            decision(grant)
            request(sessions, 503)
            assert not request(task)['ok']
            result = request(url, body=proof)
            assert set(result) == {'heartbeat', 'checked_at'}
            assert 0 <= result['checked_at'] - result['heartbeat'] <= 60
            request(url, 503, proof)
            asyncio.run(api._set_privacy_lock(SimpleNamespace(member_id='dad'), True))
            request(url, 403, proof)
            return
        decision(grant)
        if crash:
            route = session + '/rehearsal'
            assert request(session + '/receipts/latest')['empty'] is True
            proposal = request(route + '/prepare', body={'text': 'fixture'})
            confirmed = dict(text='fixture', ticket=proposal['ticket'], confirm=True)
            ref = proposal['operation']
            url = session + '/receipts/'
            assert request(route, body=confirmed) == {'result': 'unknown', 'delivery': 'not_sent'}
            assert request(url + ref)['state'] == 'unknown'
            print(ref, flush=True)
            assert input() == 'restarted'
            request(sessions, 503)
            assert request(url + ref)['state'] == 'unknown'
            decision(grant)  # same Web process; operator must separately approve the new reference
            assert request(url + 'latest')['operation'] == ref
            assert request(url + ref)['state'] == 'not_sent'
            request(route, 409, confirmed)
            print('reconciled', flush=True)
            assert input() == 'events'
            result = request(url + ref)
            assert result == dict(state='completed', sequence=5, simulated=True, delivery='not_sent', verified=True, source='verifier')
            print('close', flush=True)
            assert input() == 'closed'
            assert request(url + ref)['state'] == 'unknown'
            request(sessions, 503)
            return
        request(sessions, 503, headers=alternate)
        decision(alternate)
        assert not request(sessions, headers=alternate)['can_rehearse']
        request(sessions + '/' + SID, 404, headers=alternate)
        assert not request(task, headers=alternate)['ok']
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
        proposal = request(route + '/prepare', body=data)
        ticket = proposal['ticket']
        receipt = session + '/receipts/' + proposal['operation']
        assert request(receipt)['state'] == 'unknown'
        approved = dict(data, ticket=ticket, confirm=True)
        request(route, 409, dict(approved, text='changed'))
        assert request(route, body=approved) == {'result':'simulated', 'delivery':'not_sent'}
        request(route, 409, approved)
        assert request(receipt)['state'] == 'not_sent'
        print(proposal['operation'], flush=True)
        assert input() == 'exited'
        waiting = request(receipt)
        assert waiting['state'] == 'awaiting_verification' and not waiting['verified']
        print('awaiting', flush=True)
        assert input() == 'recorded'
        assert request(receipt) == dict(state='completed', simulated=True, delivery='not_sent', sequence=5, verified=True, source='verifier')
        from types import SimpleNamespace
        asyncio.run(api._set_privacy_lock(SimpleNamespace(member_id='dad'), True))
        request(task, 403)
        request(sessions, 403)
        for old in (first, second):
            try:
                broker.bound('dad', old, broker.sessions)
            except ValueError:
                pass
            else:
                raise AssertionError('broker retained revoked authorization')
        asyncio.run(api._set_privacy_lock(SimpleNamespace(member_id='dad'), False))
        grant.clear()
        grant.update(tests.conftest.parent_headers())
        request(sessions, 503)
        decision(grant)
        assert request(sessions)['sessions']
        print('revoke', flush=True)
        assert input() == 'revoked'
        request(sessions, 503)
        print('stop', flush=True)
        assert input() == 'stopped'
        assert not request(task)['ok']
        request(sessions, 503)
    finally:
        service.should_exit = True
        worker.join(6)
        assert not worker.is_alive()


def evidence(root, ref, app=None):
    from contextlib import closing
    from scripts.verify_router_boundary import sandbox, line
    # Fixture coordinator only: give each independent process the same synthetic run contract.
    with closing(sqlite3.connect((root / 'ledger/simulations.db').as_uri() + '?mode=ro', uri=True)) as db:
        run, target, task = db.execute('SELECT run,target,task FROM runs WHERE id=?', (ref,)).fetchone()

    def emit(source, seq, kind, **patch):
        packet = dict(ref=ref, run=run, target=target, task=task, sequence=seq, event=kind) | patch
        cmd = sandbox() + ['--ro-bind', str(root / 'evidence' / source), '/run/source',
                           '/python/bin/python3', '-I', '-S', '-B', '/app/scripts/fixture_evidence.py', source]
        return sp.check_output(cmd, input=json.dumps(packet), text=True, timeout=5).strip()

    assert emit('worker', 1, 'accepted') == 'rejected'
    assert emit('queue', 1, 'accepted', target='different') == 'rejected'
    assert emit('queue', 1, 'accepted') == 'recorded'
    assert emit('queue', 2, 'queued') == 'recorded'
    assert emit('worker', 3, 'started') == 'recorded'
    assert emit('worker', 4, 'completed') == 'rejected'
    assert emit('worker', 4, 'exited') == 'recorded'
    assert emit('worker', 5, 'checked', peak=27) == 'rejected'
    if app:
        app.stdin.write('exited\n')
        app.stdin.flush()
        assert line(app) == 'awaiting'
    assert emit('verifier', 5, 'checked') == 'recorded'
    assert emit('verifier', 5, 'checked') == 'duplicate'
    assert emit('queue', 2, 'queued') == 'rejected'


def crash_recovery(broker, reader, view, ledger):
    from contextlib import ExitStack, closing
    from scripts.verify_router_boundary import line

    # Fault injection exists only in this isolated fixture, never in the service.
    inject = """
import os
from scripts.task_receipts import Ledger
reserve = Ledger.reserve
def lost_ack(self, grant, ref):
    assert reserve(self, grant, ref)
    os._exit(71)
Ledger.reserve = lost_ack
"""
    first = broker.copy()
    i = first.index('-c') + 1
    first[i] = first[i].replace('runpy.run_module', inject + '\nrunpy.run_module')
    with ExitStack() as cleanup:
        def start(cmd):
            proc = cleanup.enter_context(sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, text=True))
            cleanup.callback(lambda: proc.kill() if proc.poll() is None else None)
            return proc

        def send(proc, data):
            proc.stdin.write(data + '\n')
            proc.stdin.flush()

        def instruction(proc, **data):
            send(proc, json.dumps(data))
            return line(proc)

        def approve(proc, app):
            reference = line(app)
            assert len(reference) == 64
            assert instruction(proc, op='approve', member='dad', project='/demo', sid=SID,
                               rights=['sessions', 'simulate'], ttl=45, reference=reference) == 'approved'
            send(app, 'approved')
            return reference

        child = start(first)
        assert line(child) == 'ready'
        stale, = view.iterdir()
        endpoints = list((view.parent / 'evidence').glob('*/evidence.sock'))
        assert len(endpoints) == 3
        app = start(reader + ['crash'])
        previous = approve(child, app)
        ref = line(app)
        assert len(ref) == 64 and child.wait(5) == 71
        assert stale.is_socket()  # only the dead fixture process's exact socket may be removed
        stale.unlink()
        for path in endpoints:
            assert path.is_socket()
            path.unlink()
        child = start(broker)
        assert line(child) == 'ready'
        send(app, 'restarted')
        assert approve(child, app) != previous
        assert line(app) == 'reconciled'
        assert instruction(child, op='event', ref=ref, sequence=1, state='accepted') == 'rejected'
        evidence(view.parent, ref)
        send(app, 'events')
        assert line(app) == 'close'
        child.stdin.close()
        assert child.wait(5) == 0
        send(app, 'closed')
        assert app.wait(8) == 0
    with closing(sqlite3.connect((ledger / 'simulations.db').as_uri() + '?mode=ro', uri=True)) as db:
        assert db.execute('SELECT id,seq,state FROM simulations').fetchall() == [(ref, 5, 'completed')]
    print('post-commit crash: one record, new approval, no resubmit, ordered simulation, EOF denied')


def verify_heartbeat(root):
    # Keep the writer open: the single fresh row lives in WAL, not the main file.
    with closing(sqlite3.connect(root / 'tasks.db')) as db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        db.execute('CREATE TABLE agent_presence(node, project, cwd, last_heartbeat_at)')
        db.commit()
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.execute("INSERT INTO agent_presence VALUES ('linux', 'demo', '/demo', ?)", (int(time.time()),))
        db.commit()
        for name in ('tasks.db', 'tasks.db-wal', 'tasks.db-shm'):
            (root / name).chmod(0o600)
        verify(root, heartbeat=True)


def broker_command(base, root, *, heartbeat, mounts=()):
    flags = ['--heartbeat-node', 'linux'] if heartbeat else ['--synthetic-evidence']
    return base + ['--ro-bind', str(root), '/fixture', *mounts, '--bind', str(root / 'view'), '/fixture/view',
                   '/python/bin/python3', '-I', '-S', '-B', '-u', '-c',
                   "import runpy,sys;sys.path[:0]=['/app','/packages'];runpy.run_module('scripts.task_broker',run_name='__main__')",
                   '/fixture', '--project', '/demo', *flags]


def verify(root, crash=False, heartbeat=False, coexist=None):
    from scripts.verify_router_boundary import sandbox, line
    ledger = root / 'ledger'
    mounts = []
    if not heartbeat:
        seed(root)
        (root / 'evidence').mkdir(mode=0o700)
        for role in ('queue', 'worker', 'verifier'):
            (root / 'evidence' / role).mkdir(mode=0o700)
        ledger.mkdir(mode=0o700)
        mounts = ['--bind', str(ledger), '/fixture/ledger', '--bind', str(root / 'evidence'), '/fixture/evidence']
    view = root / 'view'
    view.mkdir(mode=0o700)
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    base = sandbox() + ['--ro-bind', sysconfig.get_path('purelib'), '/packages',
                        '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'XIAOSHU_SKIP_WARMUP', '1']
    broker = broker_command(base, root, heartbeat=heartbeat, mounts=mounts)
    reader = base + ['--ro-bind', str(view), '/run/tasks', '--setenv', 'XIAOSHU_TASK_VIEW', '/run/tasks']
    if coexist is not None:
        reader += ['--ro-bind', str(coexist / 'view'), '/run/heartbeat',
                   '--setenv', 'XIAOSHU_HEARTBEAT_VIEW', '/run/heartbeat']
    reader += ['/python/bin/python3', '-I', '-S', '-B', '-u', '/app/scripts/verify_task_boundary.py']
    if heartbeat:
        reader.append('heartbeat')
    if coexist is not None:
        from scripts.verify_heartbeat_coexistence import exercise
        beat = broker_command(base, coexist, heartbeat=True)
        exercise(broker, reader + ['coexist'], beat, coexist)
        assert not any(view.iterdir())
        assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file() and ledger not in p.parents}
        return
    if crash:
        return crash_recovery(broker, reader, view, ledger)
    with sp.Popen(broker, stdin=sp.PIPE, stdout=sp.PIPE, text=True) as child:
        try:
            assert line(child) == 'ready'
            with sp.Popen(reader, stdin=sp.PIPE, stdout=sp.PIPE, text=True) as app:
                try:
                    def control(data, expected):
                        child.stdin.write(json.dumps(data) + '\n')
                        child.stdin.flush()
                        assert line(child) == expected
                        app.stdin.write(expected + '\n')
                        app.stdin.flush()

                    # Simulate the trusted operator outside the Web namespace. No live source.
                    if heartbeat:
                        control(dict(op='approve', member='dad', project='/demo', node='linux', ttl=15,
                                     rights=['heartbeat'], reference=line(app)), 'approved')
                        assert app.wait(timeout=15) == 0
                        child.stdin.close()
                        assert child.wait(timeout=5) == 0
                        assert not any(view.iterdir())
                        assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
                        print('isolated heartbeat: same-origin UI, WAL, one read, replay denied, relock, unchanged, socket removed')
                        return
                    for index, rights in enumerate((['tasks', 'sessions', 'history', 'simulate'], ['sessions'], ['sessions'])):
                        reference = line(app)
                        assert len(reference) == 64 and reference.isalnum()
                        control(dict(op='approve', member='dad', project='/demo', sid=SID, ttl=45,
                                     rights=rights, reference=reference), 'approved')
                        if index == 1:
                            ref = line(app)
                            evidence(root, ref, app)
                            app.stdin.write('recorded\n')
                            app.stdin.flush()
                    assert line(app) == 'revoke'
                    control(dict(op='revoke', reference=reference), 'revoked')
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
    assert before == {path: path.read_bytes() for path in root.rglob('*') if path.is_file() and ledger not in path.parents}
    print('isolated HTTP: independent decisions, two grants, partial rights, two-way revoke checks, simulated/not_sent, replay denied, source unchanged')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    if Path(__file__) == Path('/app/scripts/verify_task_boundary.py') and sys.flags.isolated:
        web(sys.argv[1:] == ['crash'], sys.argv[1:] == ['heartbeat'], sys.argv[1:] == ['coexist'])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--heartbeat-only', action='store_true', help='isolated fixture only; no live input')
        args = parser.parse_args()
        with tempfile.TemporaryDirectory(dir='/tmp') as base:
            verify_heartbeat(Path(base))
        if args.heartbeat_only:
            raise SystemExit(0)
        for crash in (False, True):
            with tempfile.TemporaryDirectory(dir='/tmp') as base:
                verify(Path(base), crash)
