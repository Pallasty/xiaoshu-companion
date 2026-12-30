"""Linux offline contract: Web, local approver and simulator in separate namespaces."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import selectors
import socket
import subprocess as sp
import sys
import sysconfig
import tempfile
import threading
import time


def web(expected):
    # This branch runs only inside the minimal Web sandbox, never on the host.
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    assert not any(Path(p).exists() for p in ('/home', '/root', '/state', '/run/user', '/run/rehearsal.db'))
    assert not any(k in os.environ for k in ('SSH_AUTH_SOCK', 'XIAOSHU_ROUTER_SSH', 'DBUS_SESSION_BUS_ADDRESS'))
    for path in (Path('/run/status'), Path('/run/attempt')):
        assert len(list(path.iterdir())) == 1 and os.statvfs(path).f_flag & os.ST_RDONLY
    sys.path[:0] = ['/app', '/packages']
    import tests.conftest  # allocate temporary household and AB databases BEFORE app import
    import uvicorn
    from server import app as api

    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.listen()
    service = uvicorn.Server(uvicorn.Config(api.app, lifespan='on', access_log=False, log_level='error'))
    worker = threading.Thread(target=service.run, kwargs={'sockets': [sock]}, daemon=True)
    worker.start()

    def request(path, code, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request('GET' if body is None else 'POST', path, None if body is None else json.dumps(body),
                         {'Content-Type': 'application/json', **(headers or {})})
            response = conn.getresponse()
            raw = response.read()
            assert response.status == code and b'/run/' not in raw and b'.sock' not in raw
            return json.loads(raw)
        finally:
            conn.close()

    try:
        for _ in range(100):
            if service.started:
                break
            time.sleep(.05)
        assert service.started
        url = '/api/parent/router/rehearsal'
        grant = tests.conftest.parent_headers()
        request(url + '/prepare', 403, {})
        request('/api/parent/router/reboot/prepare', 403, {}, grant)
        prep = request(url + '/prepare', 200, {}, grant)
        data = {'ticket': prep['ticket'], 'confirm': True}
        request(url, 400, dict(data, command='other'), grant)
        request(url, 409, data, tests.conftest.parent_headers())
        print(prep['reference'], flush=True)  # parent harness pipe only
        assert input() == 'continue'
        assert request(url, 200, data, grant) == {'result': expected}
        request(url, 409, data, grant)
        status = request('/api/home/devices', 200)['adapters']['internet_router']
        assert status['reachable'] and not status['rehearsal_available']
    finally:
        service.should_exit = True
        worker.join(6)
        assert not worker.is_alive()


def sandbox(source=None):
    source = source or Path(__file__).resolve().parents[1]
    cmd = ['bwrap', '--unshare-all', '--unshare-user', '--disable-userns', '--new-session',
           '--die-with-parent', '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr',
           '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
           '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp', '--clearenv',
           '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin',
           '--ro-bind', str(Path(sys.base_prefix).resolve()), '/python']
    for name in ('passwd', 'group', 'ld.so.cache', 'nsswitch.conf', 'localtime'):
        path = Path('/etc') / name
        if path.is_file():
            cmd += ['--ro-bind', str(path.resolve()), str(path)]
    for name in ('server', 'scripts', 'tests', 'web'):
        cmd += ['--ro-bind', str(source / name), '/app/' + name]
    return cmd + ['--chdir', '/app']


def line(proc):
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        assert selector.select(12), 'isolated process timed out'
        return proc.stdout.readline().strip()


def run(mode, base):
    from server import router_receipt
    root, status = base / 'state', base / 'status'
    view = root / 'view'
    for path in (root, view, status):
        path.mkdir(mode=0o700)
    router_receipt.write(status / router_receipt.NAME, dict(reachable=True, uptime_s=33, default_route=True))
    cmd = sandbox()
    private = cmd + ['--bind', str(root), '/state', '/python/bin/python3', '-B', '-m']
    executor = private + ['scripts.router_executor', '/state']
    expected = 'simulated' if mode == 'approve' else 'rejected'
    reader = cmd + ['--ro-bind', sysconfig.get_path('purelib'), '/packages',
                    '--ro-bind', str(view), '/run/attempt', '--ro-bind', str(status), '/run/status',
                    '--setenv', 'XIAOSHU_ROUTER_RECEIPT', '/run/status/router-status.json',
                    '--setenv', 'XIAOSHU_ROUTER_REHEARSAL_VIEW', '/run/attempt',
                    '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'XIAOSHU_SKIP_WARMUP', '1',
                    '/python/bin/python3', '-I', '-S', '-B', '-u', '/app/scripts/verify_router_boundary.py', expected]
    with sp.Popen(executor, stdout=sp.PIPE, text=True) as child:
        try:
            assert line(child) == 'ready'
            with sp.Popen(reader, stdout=sp.PIPE, stdin=sp.PIPE, text=True) as app:
                try:
                    code = line(app)
                    assert re.fullmatch('[a-f0-9]{12}', code)
                    # Synthetic operator only. Never bridge a real Web request into this fixture.
                    for action in {'none': [], 'approve': ['approve'], 'revoke': ['approve', 'revoke']}[mode]:
                        sp.run(private + ['scripts.router_approval', '/state', action], input=code + '\n',
                               text=True, stdout=sp.DEVNULL, timeout=4, check=True)
                    app.communicate('continue\n', timeout=15)
                    assert app.returncode == 0
                finally:
                    if app.poll() is None:
                        app.kill()
            assert child.wait(4) == (0 if mode == 'approve' else 1)
        finally:
            if child.poll() is None:
                child.kill()
    assert not list(view.iterdir())
    if mode == 'approve':
        retry = sp.run(executor, capture_output=True, timeout=4)
        assert retry.returncode == 1 and not retry.stdout and not retry.stderr
    print(f'{mode}: {expected}; replay denied, socket removed, read-only status retained')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    if Path(__file__) == Path('/app/scripts/verify_router_boundary.py') and sys.flags.isolated:
        web(sys.argv[1])
    else:
        argparse.ArgumentParser(description=__doc__).parse_args()
        for case in ('none', 'revoke', 'approve'):
            with tempfile.TemporaryDirectory(dir='/tmp') as folder:
                run(case, Path(folder))
