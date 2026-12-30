"""Two isolated fixture brokers, one Web process. No live inputs or external listeners."""
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3
import subprocess as sp
import tempfile
import time

from .verify_router_boundary import line
from .verify_task_boundary import SID, verify


def coexistence(request, api, grant, decision):
    from types import SimpleNamespace
    import asyncio
    runtime = api.RUNTIME
    tasks = runtime.freehand_sessions
    url = '/api/parent/freehand/heartbeat'
    binding = url + '/binding'
    sessions = '/api/parent/freehand/sessions'
    session = sessions + '/' + SID
    original = request('/api/parent/freehand/binding')['reference']
    request(binding, 503)
    decision(grant)
    request('/api/parent/freehand/focus', body={'sid': SID})
    route = session + '/rehearsal'
    ticket = request(route + '/prepare', body={'text': 'demo'})
    receipt = session + '/receipts/' + ticket['operation']

    def unchanged():
        assert runtime.freehand_sessions is tasks
        assert request('/api/parent/freehand/binding')['reference'] == original
        assert request(sessions)['focus'] == SID
        assert request(session)['messages'] and request('/api/parent/node_tasks')['ok']

    previous = original
    for phase in ('detach', 'crash', 'lock'):
        unchanged()
        print('attach', flush=True)
        assert input() == 'attached'
        info = request(binding)
        assert info['member'] == 'dad' and info['reference'] not in (original, previous)
        request(url, 409, {'reference': previous})
        previous = info['reference']
        proof = {'reference': previous}
        request(url, 503, proof)
        print(previous, flush=True)
        assert input() == 'approved'
        unchanged()
        if phase == 'detach':
            assert request(url, body=proof)['heartbeat'] is not None
            request(url, 503, proof)
            assert request(route, body=dict(text='demo', ticket=ticket['ticket'], confirm=True)) == {
                'result': 'simulated', 'delivery': 'not_sent'}
        assert request(receipt)['state'] == 'not_sent'
        if phase == 'lock':
            beat = runtime.heartbeat_client
            asyncio.run(api._set_privacy_lock(SimpleNamespace(member_id='dad'), True))
            request(url, 403, proof)
            request(sessions, 403)
            for client, method in ((tasks, tasks.sessions), (beat, beat.checked_read)):
                try:
                    client.bound('dad', grant['X-Advanced-Token'], method)
                except ValueError:
                    pass
                else:
                    raise AssertionError('revoked fixture grant still active')
        print(phase, flush=True)
        assert input() == 'gone'
        if phase != 'lock':
            request(url, 503, proof)
            request(binding, 503)
            unchanged()
            assert request(receipt)['state'] == 'not_sent'


def exercise(task_cmd, reader, beat_cmd, source):
    view = source / 'view'
    before = {p: p.read_bytes() for p in source.glob('tasks.db*')}
    with ExitStack() as stack:
        def start(command):
            proc = stack.enter_context(sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE, text=True))
            stack.callback(lambda: proc.kill() if proc.poll() is None else None)
            return proc

        def send(proc, msg):
            proc.stdin.write(msg + '\n')
            proc.stdin.flush()

        def approve(proc, **scope):
            ref = line(app)
            assert len(ref) == 64
            send(proc, json.dumps(dict(op='approve', reference=ref, member='dad', project='/demo', ttl=45, **scope)))
            assert line(proc) == 'approved'
            send(app, 'approved')

        tasks = start(task_cmd)
        assert line(tasks) == 'ready'
        app = start(reader)
        approve(tasks, sid=SID, rights=['tasks', 'sessions', 'history', 'simulate'])
        for phase in ('detach', 'crash', 'lock'):
            assert line(app) == 'attach'
            beat = start(beat_cmd)
            assert line(beat) == 'ready'
            endpoint, = view.iterdir()
            send(app, 'attached')
            approve(beat, node='linux', rights=['heartbeat'])
            assert line(app) == phase
            if phase == 'crash':
                beat.kill()
                assert beat.wait(5) != 0
                # Only the exact dead fixture's path, never a live or user-supplied endpoint.
                assert endpoint.is_socket()
                endpoint.unlink()
            else:
                beat.stdin.close()
                assert beat.wait(5) == 0
            assert not any(view.iterdir())
            send(app, 'gone')
        assert app.wait(10) == 0
        tasks.stdin.close()
        assert tasks.wait(5) == 0
    assert before == {p: p.read_bytes() for p in source.glob('tasks.db*')}
    print('coexistence: task focus/history/receipt preserved; detach, crash, stale reference and dual lock passed')


def main():
    if not __debug__:
        raise SystemExit('assertions required')
    with tempfile.TemporaryDirectory(dir='/tmp') as a, tempfile.TemporaryDirectory(dir='/tmp') as b:
        source = Path(b)
        with closing(sqlite3.connect(source / 'tasks.db')) as db:
            db.execute('CREATE TABLE agent_presence(node, project, cwd, last_heartbeat_at)')
            db.execute("INSERT INTO agent_presence VALUES ('linux', 'demo', '/demo', ?)", (int(time.time()),))
            db.commit()
        (source / 'tasks.db').chmod(0o600)
        (source / 'view').mkdir(mode=0o700)
        verify(Path(a), coexist=source)


if __name__ == '__main__':
    main()
