"""Exercise the old phone and server with one optional desktop-only asset. No installation."""
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile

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
uvicorn.Server(uvicorn.Config(app.app, lifespan='on', log_level='error')).run(sockets=[socket.socket(fileno=0)])
'''


def main():
    if (sys.argv[1:] or os.geteuid() == 0 or not sys.flags.isolated or not sys.dont_write_bytecode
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
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            url = f'http://127.0.0.1:{listener.getsockname()[1]}'
            app = sp.Popen([*cmd, '-c', PROBE], stdin=listener)
        try:
            env = {'PATH':'/usr/bin:/bin', 'HOME':tmp, 'NODE_PATH':os.environ.get('NODE_PATH','')}
            with sp.Popen(['/usr/bin/node', c.ROOT/'tests/test_legacy_phone.cjs', url, asset, SID],
                          env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE) as browser:
                try:
                    assert line(browser) == 'selected'
                    os.utime(journal, (1780000060, 1780000060))
                    browser.stdin.write('changed\n'); browser.stdin.flush()
                    assert line(browser) == 'complete'
                    assert browser.wait(timeout=8) == 0
                finally:
                    if browser.poll() is None:
                        browser.terminate()
        finally:
            app.terminate()
            try:
                app.wait(timeout=6)
            except sp.TimeoutExpired:
                app.kill(); app.wait()
        assert original == c.manifest(tree)
    print('PASS original phone assets and server, optional desktop selection, two reads, change and cancel')


if __name__ == '__main__':
    main()
