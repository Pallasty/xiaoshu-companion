"""Exercise the old phone and server with one optional desktop-only asset. No installation."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import zipfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import verify_companion_candidate as c
from scripts.verify_router_boundary import line
from scripts.verify_task_boundary import SID, seed


def desktop_asset():
    old = c.blob(c.BASE, 'web/home-operations.js')
    insert = c.section((c.ROOT/'web/home-operations.js').read_bytes(),
                       b'  // Desktop-only compatibility candidate', b'    return direct;')
    hook = b'  function clear() {\n'
    return c.once(old, hook, insert + hook + b'    direct();\n')


def pack(target):
    """Build the single-file desktop application with no dependency on a checkout at runtime."""
    old = c.blob(c.BASE, 'web/home-operations.js').decode().split('window.setupHomeOperations = ', 1)[1].rstrip(';\n')
    asset = desktop_asset()
    if hashlib.sha256(asset).hexdigest() != '343c4ad9bdc8a089e74afb8562e820c2468e51a4d9a53853b36ad9f1e92aacf7':
        raise ValueError('unexpected desktop build')
    template = Path(__file__).with_name('companion_trial.js.in').read_text()
    script = template.replace('/*OLD*/', json.dumps(old)).replace('/*DESKTOP*/', asset.decode())
    with target.open('xb') as f:
        f.write(b'#!/usr/bin/python3 -IB\n')
        with zipfile.ZipFile(f, 'w') as pkg:
            pkg.writestr(zipfile.ZipInfo('__main__.py'), 'from trial import main\nmain()\n')
            pkg.writestr(zipfile.ZipInfo('trial.py'), Path(__file__).with_name('companion_trial.py').read_bytes())
            pkg.writestr(zipfile.ZipInfo('companion_trial.js.in'), script)
    target.chmod(0o700)


PROBE = '''
from pathlib import Path
import os
import socket
from unittest.mock import AsyncMock
import uvicorn
from server import app
from server.ab_bridge import AbStatus
assert {n for _,n in socket.if_nameindex()} == {'lo'} and not Path('/home').exists()
r = app.RUNTIME
r.controls.family_daily_mode = True
r.ab.get_status = AsyncMock(return_value=AbStatus(True, 'demo'))
r.router.check_fast_llm_health = AsyncMock(return_value=True)
app._stream_tts_reply = AsyncMock()
app.record_and_sync_op_logs = AsyncMock()
assert not r.freehand_sessions.can_send()
@app.app.middleware('http')
async def check_scope(request, call_next):
    path = request.url.path
    if request.method == 'GET' and path in {
        '/api/household/members/dad/agent_policy', '/api/parent/advanced/role_workflows',
        '/api/parent/advanced/terminal_access',
    }:
        return await call_next(request)
    if path.startswith('/api/') and path not in {
        '/api/parent/advanced/setup_passcode', '/api/parent/advanced/status', '/api/parent/advanced/unlock',
        '/api/parent/advanced/lock', '/api/parent/freehand/focus', '/api/household/members',
    }:
        # Never let an unexpected endpoint run in this fixture, even if the page ignores a 403.
        Path('/fixture/unexpected').touch()
        raise AssertionError('unexpected synthetic API: ' + path)
    return await call_next(request)
# One synthetic app, with a second TLS listener for the Linux window only.
class Fixture(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets)
        if 'TLS_FD' not in os.environ:
            return
        import asyncio, ssl
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain('/fixture/demo.crt', '/fixture/demo.key')
        loop = asyncio.get_running_loop()
        def protocol():
            return self.config.http_protocol_class(config=self.config, server_state=self.server_state,
                                                  app_state=self.lifespan.state, _loop=loop)
        self.servers.append(await loop.create_server(protocol, ssl=tls,
                            sock=socket.socket(fileno=int(os.environ['TLS_FD']))))
Fixture(uvicorn.Config(app.app, lifespan='on', log_level='error')).run(sockets=[socket.socket(fileno=0)])
'''


def main():
    if sys.argv[1:] == ['--pack']:
        pack(Path('xiaoshu-focus.pyz'))
        return
    tls = sys.argv[1:] == ['--linux-tls']
    linux = tls or sys.argv[1:] == ['--linux']
    if ((sys.argv[1:] and not linux) or os.geteuid() == 0 or not sys.flags.isolated or not sys.dont_write_bytecode
            or sys.prefix == sys.base_prefix or not __debug__):
        raise SystemExit('Use project venv with -IB')
    with tempfile.TemporaryDirectory(prefix='xs-stock-', dir='/tmp') as tmp:
        root = Path(tmp)
        tree, state, source = root/'site', root/'state', root/'synthetic'
        for folder in (state, source):
            folder.mkdir(mode=0o700)
        c.prepare(tree)
        original = c.manifest(tree)
        asset = root/'desktop.js'
        asset.write_bytes(desktop_asset())
        seed(source)
        journal = source/'sessions'/SID/'log/journal.jsonl'
        os.utime(journal, (1780000000, 1780000000))
        cmd = c.sandbox(tree, state, 'legacy')
        cmd[-2:-2] = ['--ro-bind',source/'sessions'/SID,'/work/sessions/'+SID]
        for key, value in {'FREEHAND_HOME':'/work','XIAOSHU_FREEHAND_PROJECTS':'/demo',
                           'XIAOSHU_RUNTIME_DIR':'/fixture','XIAOSHU_HOUSEHOLD_DB':'/fixture/demo.db',
                           'XIAOSHU_AB_DB':'/fixture/family/state.db','XIAOSHU_AB_CLI_BIN':'/bin/false',
                           'XIAOSHU_DEFAULT_MEMBER_ID':'dad'}.items():
            cmd[-2:-2] = ['--setenv', key, value]
        with socket.socket() as listener, socket.socket() as secure:
            fds = ()
            if tls:
                secure.bind(('127.0.0.1', 0))
                secure.listen()
                fds = (secure.fileno(),)
                cmd[-2:-2] = ['--setenv', 'TLS_FD', str(secure.fileno())]
                sp.run(['/usr/bin/openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256',
                        '-nodes', '-days', '1', '-subj', '/CN=fixture.invalid', '-addext', 'subjectAltName=IP:127.0.0.1',
                        '-keyout', 'demo.key', '-out', 'demo.crt'], check=True, cwd=state, stderr=sp.DEVNULL)
                pin = root/'trial.pyz.local.crt'
                pin.write_bytes((state/'demo.crt').read_bytes())
                pin.chmod(0o600)
                desktop_url = f'https://127.0.0.1:{secure.getsockname()[1]}'
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            url = f'http://127.0.0.1:{listener.getsockname()[1]}'
            app = sp.Popen([*cmd, '-c', PROBE], stdin=listener, pass_fds=fds)
        try:
            env = {'PATH':'/usr/bin:/bin', 'HOME':tmp, 'NODE_PATH':os.environ.get('NODE_PATH','')}
            with sp.Popen(['/usr/bin/node', c.ROOT/'tests/test_legacy_phone.cjs', url, asset, SID, 'linux' if linux else 'desktop'],
                          env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE) as browser:
                desktop = None
                try:
                    if linux:
                        assert line(browser) == 'ready'
                        env.update({key:os.environ[key] for key in ('DISPLAY', 'XAUTHORITY', 'WAYLAND_DISPLAY',
                                    'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS', 'LANG') if key in os.environ})
                        pack(root/'trial.pyz')
                        with (root/'gtk.stderr').open('xb') as errors:
                            desktop = sp.Popen(['/usr/bin/python3', '-IB', c.ROOT/'tests/companion_trial_gtk.py',
                                                desktop_url if tls else url, root/'trial.pyz'], env=env, text=True, stderr=errors,
                                               stdin=sp.PIPE, stdout=sp.PIPE)
                        assert line(desktop) == 'selected'
                        print('focused', file=browser.stdin, flush=True)
                    assert line(browser) == 'selected'
                    os.utime(journal, (1780000060, 1780000060))
                    browser.stdin.write('changed\n'); browser.stdin.flush()
                    if desktop:
                        assert line(browser) == 'stop'
                        print('stop', file=desktop.stdin, flush=True)
                        assert line(desktop) == 'cancelled' and desktop.wait(timeout=5) == 0
                        print('cancelled', file=browser.stdin, flush=True)
                    assert line(browser) == 'complete'
                    assert browser.wait(timeout=8) == 0
                finally:
                    if desktop and desktop.poll() is None:
                        desktop.kill(); desktop.wait()
                    if browser.poll() is None:
                        browser.terminate()
                    if desktop:
                        log = (root/'gtk.stderr').read_text(errors='replace')
                        if log:
                            print('GTK:', log, file=sys.stderr)
                        assert not any(tag in log for tag in ('free()', 'malloc', 'corrupt', 'CRITICAL', 'Traceback')), \
                            'desktop subprocess reported a runtime failure'
        finally:
            app.terminate()
            try:
                app.wait(timeout=6)
            except sp.TimeoutExpired:
                app.kill(); app.wait()
        assert not (state/'unexpected').exists()
        assert original == c.manifest(tree)
    if tls:
        print('PASS TLS preflight and WebKit HTTPS/WSS with dedicated loopback leaf')
    if linux:
        print('PASS ephemeral WebKit desktop, original unlock, trusted confirmation, cancel and lock')
    print('PASS original phone: locked denial, both permission controls, unlocked without focus, no settings writes')
    print('PASS original phone assets and server, optional desktop selection, two reads, change and cancel')


if __name__ == '__main__':
    main()
