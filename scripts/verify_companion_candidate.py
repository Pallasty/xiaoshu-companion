"""B42: build and exercise an offline six-file overlay, never install it."""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path
import subprocess as sp
import sys
import sysconfig
import tempfile

if __package__:
    from .verify_task_backport import BASE, ROOT, blob, git, manifest
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verify_task_backport import BASE, ROOT, blob, git, manifest


PARENT = '901fa6bc25e0ebb93d02bfc13b5eb3cd010928be'
DONOR = 'a87c56e8b0573d02c089ea8fa441bf4b0edf7962'
ORIGINAL = ('server/app.py', 'server/task_focus.py', 'web/app.js', 'web/styles.css')
NEW = ('server/compute_center.py', 'server/task_results.py')
ASSETS = ('web/app.js', 'web/styles.css')
EXPECTED = {
    'server/app.py': 'a193c9c2657f36db9469e97142b6d684267ba8bd7ebca81b04f8b7b43e26c763',
    'server/compute_center.py': 'addedbd09b5bc039c456c4583f12776f16283871661e80ea543079ed61b6871a',
    'server/task_focus.py': '6b0272b06ab539d2b81aff1e9c32ca45f21903fa260cc894255d3fd58d79388a',
    'server/task_results.py': '57979f42a470c2ae761fc207b2a1df0687e36ae07c56f725c8ee9ef217e129bd',
    'web/app.js': 'ff79fca40526e96d6edd04c9f06b68a10d8bc4806bfdbbe5978259dfd9256e05',
    'web/styles.css': 'fe162f17d37b84fce369427f8abf0bcaaa44477790ed01121a92fcfbe95bf4ac',
}


def once(data, old, new):
    if data.count(old) != 1:
        raise ValueError('unexpected source anchor')
    return data.replace(old, new)


def merge(path, remove):
    # Omit the newer broker or panel cleanup from BOTH sides of the feature delta.
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for ref in (BASE, PARENT, DONOR):
            data = blob(ref, path)
            if ref != BASE:
                if not data.count(remove):
                    raise ValueError('unexpected parent API')
                data = data.replace(remove, b'')
            file = Path(tmp) / ref
            file.write_bytes(data)
            files.append(file)
        return git('merge-file', '-p', *files)


def legacy_center():
    source = blob(DONOR, 'server/compute_center.py')
    source = once(source, b'from .task_broker import member_call\n', b'')
    source = once(source, b'member_call(runtime, grant, fh.session_info, ref.sid)',
                  b'asyncio.to_thread(fh.session_info, ref.sid)')
    # Only the registered heartbeat exists here. No W3 adapter or second CPU sample.
    start = source.index(b"    if kind in ('overview', 'windows', 'compare') and allow_tasks:")
    end = source.index(b"    if kind == 'overview' and allow_tasks:", start)
    source = source[:start] + b"""    if kind in ('overview', 'windows') and allow_tasks:
        probes['windows'] = _legacy_windows(runtime)
""" + source[end:]
    source = once(source, b'    if rows:\n        await nodes.recheck_windows(rows)\n', b'')
    return source + b'''

async def _legacy_windows(runtime):
    import os
    from pathlib import Path
    try:
        profiles = await asyncio.to_thread(nodes._registry, Path(os.environ['XIAOSHU_NODE_REGISTRY']))
        node = profiles['windows'][3]
    except (KeyError, OSError, ValueError, RecursionError):
        return [], None
    _, status, capabilities = await nodes._observe('windows', runtime, node)
    return [dict(status=status, capabilities=capabilities)], None
'''


def mobile_script():
    script = merge('web/app.js', b'    clearNodeTasks();\n')
    marker = b'  const resumeDaily = document.getElementById("resumeDaily");'
    patch = (ROOT / 'scripts/companion_dialog.js.in').read_bytes()
    script = once(script, marker, patch + marker)
    for button in (b'idDialog', b'portraitDialog', b'personalDialog'):
        call = button + b'.showModal();'
        script = once(script, call, b'if (!requireDialog()) return;\n    ' + call)
    script = once(script, b'if (msg.memory_draft &&', b'if (nativeDialogs && msg.memory_draft &&')
    return script.replace(b'Dialog.close()', b'Dialog.close?.()')


def build():
    for path in ('server/task_focus.py', 'web/styles.css'):
        if blob(BASE, path) != blob(PARENT, path):
            raise ValueError('unrelated changes in donor')
    return {
        'server/app.py': merge('server/app.py', b'from .task_broker import HeartbeatClient, TaskClient, member_call\n'),
        'web/app.js': mobile_script(),
        'server/task_focus.py': blob(DONOR, 'server/task_focus.py'),
        'web/styles.css': blob(DONOR, 'web/styles.css') + b'\ndialog:not([open]) { display: none !important; }\n',
        'server/compute_center.py': legacy_center(),
        'server/task_results.py': blob(DONOR, 'server/task_results.py'),
    }


def candidate():
    files = build()
    if {p: hashlib.sha256(b).hexdigest() for p, b in files.items()} != EXPECTED:
        raise ValueError('not the reviewed six-file overlay')
    return files


COMMON = ('test_home_operations.py', 'test_status_relay.py', 'test_family_privacy_lock.py',
          'test_daily_readonly_role_workflows.py', 'test_phase1_workflow_boundaries.py',
          'test_task_continuity.py', 'test_node_directory.py')


def prepare(tree):
    # Only the two public source trees. Tests are separate and never in the output.
    for entry in git('ls-tree', '-rz', BASE, '--', 'server', 'web').rstrip(b'\0').split(b'\0'):
        meta, raw = entry.split(b'\t', 1)
        name = raw.decode()
        path = Path(name)
        if not meta.startswith(b'100644 blob ') or path.is_absolute() or '..' in path.parts:
            raise ValueError('unexpected source')
        dest = tree / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob(BASE, name))
    if any((tree / p).exists() for p in NEW):
        raise ValueError('new module already exists')
    tests = tree / 'tests'
    tests.mkdir()
    for test in (*COMMON, 'conftest.py', 'test_home_operations.cjs'):
        (tests / test).write_bytes(blob(BASE, 'tests/' + test))
    (tests / 'test_transition.py').write_bytes((ROOT / 'scripts/companion_transition.py.in').read_bytes())


def sandbox(tree, state, phase):
    python = Path(sys.base_prefix).resolve()
    binary = Path(sys.executable).resolve().relative_to(python)
    return ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
            '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
            '--symlink', 'usr/lib64', '/lib64', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
            '--ro-bind', python, '/python', '--ro-bind', sysconfig.get_path('purelib'), '/packages',
            '--ro-bind', tree, '/app', '--bind', state, '/fixture', '--chdir', '/app',
            '--setenv', 'PYTHONPATH', '/packages', '--setenv', 'PHASE', phase,
            '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin',
            '--setenv', 'XIAOSHU_SKIP_WARMUP', '1', Path('/python') / binary, '-B']


def exercise(tree, state, phase):
    print(phase, flush=True)
    tests = [*COMMON, 'test_transition.py']
    if phase == 'candidate':
        tests.append('test_task_results.py')
    sp.run([*sandbox(tree, state, phase), '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--tb=short',
            *['tests/' + t for t in tests]], check=True, timeout=130)
    with tempfile.TemporaryDirectory() as home:
        env = {'PATH': '/usr/bin:/bin', 'HOME': home, 'NODE_PATH': os.environ.get('NODE_PATH', '')}
        test = 'test_focus_card.cjs' if phase == 'candidate' else 'test_home_operations.cjs'
        sp.run(['/usr/bin/node', 'tests/' + test], cwd=tree, env=env, check=True, timeout=75)


RETIRED = {'upgrade': {'server/app.py': '8e490d8f6380c3651553bb61b5f4d187ce506aedab1a4f8ded28b1bbda68c878',
             'web/app.js': '0288aa77511bedffc807dc03734f62528edc6312751ff538e239e58c81b69589'},
 'fallback': {'server/app.py': 'e0076bb01b144810ad2ff9794983426701f1e945b8041353c4036c54836220af',
              'web/app.js': 'bd4cfbad79f155312f08af250f5364618f6be3abc3f8426c8f4884f90b14f3e7'}}


def retire(files):
    server = files['server/app.py']
    server = once(server, b'from .parent_workspace import query_node_tasks\n', b'')
    old = section(server, b'@app.get("/api/parent/node_tasks")', b'@app.get("/api/household/history")')
    server = once(server, old, b'''@app.get("/api/parent/node_tasks")
async def get_parent_node_tasks():
    return JSONResponse({"ok": False, "error": "aggregate_retired"}, status_code=410,
                        headers={"Cache-Control": "no-store"})


''')
    js = files['web/app.js']
    js = once(js, section(js, b'  async function refreshNodeTasks()', b'  async function saveAgentPolicy()'), b'')
    js = once(js, b'  if (refreshNodeTasksBtn) {\n    refreshNodeTasksBtn.addEventListener("click", refreshNodeTasks);\n  }', b'')
    js = once(js, b'  const refreshNodeTasksBtn = document.getElementById("refreshNodeTasksBtn");',
              b'  document.getElementById("refreshNodeTasksBtn")?.remove();')
    for op in (b'add', b'remove'):
        js = once(js, b'if (refreshNodeTasksBtn) refreshNodeTasksBtn.classList.' + op + b'("hidden");', b'')
    if b'query_node_tasks' in server or b'/api/parent/node_tasks' in js:
        raise ValueError('old reader still present')
    return files | {'server/app.py':server, 'web/app.js':js}


def digests(files):
    return {p: hashlib.sha256(b).hexdigest() for p, b in files.items()}


def closed_pair():
    upgrade = retire(candidate())
    fallback = retire({p: blob(BASE, p) for p in ('server/app.py','web/app.js')})
    if digests(fallback) != RETIRED['fallback'] or digests(upgrade) != EXPECTED | RETIRED['upgrade']:
        raise ValueError('not the reviewed closed pair')
    return upgrade, fallback


def verify(files, fallback=None):
    with tempfile.TemporaryDirectory(prefix='xs-b42-', dir='/tmp') as tmp:
        tree, state = Path(tmp) / 'tree', Path(tmp) / 'state'
        state.mkdir()
        prepare(tree)
        if fallback is not None:
            # Both sides of the switch must already deny the aggregate. Never boot the old route.
            if (files, fallback) != closed_pair():
                raise ValueError('unexpected release pair')
            for name, data in fallback.items():
                (tree / name).write_bytes(data)
            with (tree / 'tests/test_transition.py').open('ab') as probe:
                probe.write((ROOT / 'scripts/retired_aggregate.py.in').read_bytes())
        saved = {p: (tree / p).read_bytes() for p in ORIGINAL}
        times = {p: (tree / p).stat().st_mtime_ns for p in ASSETS}
        original = manifest(tree)
        fixture = 'tests/fixtures/task_result_demo.json'
        for phase in ('baseline', 'candidate', 'rollback'):
            if phase == 'candidate':
                (tree / fixture).parent.mkdir()
                (tree / fixture).write_bytes(blob(DONOR, fixture))
                for name in ('test_task_continuity.py', 'test_task_results.py', 'test_focus_card.cjs'):
                    (tree / 'tests' / name).write_bytes(blob(DONOR, 'tests/' + name))
            if phase == 'rollback':
                (tree / fixture).unlink()
                (tree / fixture).parent.rmdir()
                for name in ('test_task_results.py', 'test_focus_card.cjs'):
                    (tree / 'tests' / name).unlink()
                test = 'tests/test_task_continuity.py'
                (tree / test).write_bytes(blob(BASE, test))
            if phase != 'baseline':
                for path, data in (files if phase == 'candidate' else saved).items():
                    (tree / path).write_bytes(data)
                if phase == 'rollback':
                    for path in NEW:
                        (tree / path).unlink()
                for path, stamp in times.items():
                    t = stamp + (1_000_000_000 if phase == 'candidate' else 0)
                    os.utime(tree / path, ns=(t, t))
            before = manifest(tree)
            changed = {k: v for k, v in before.items() if not k.startswith('tests/') and original.get(k) != v}
            if changed != (digests(files) if phase == 'candidate' else {}) or original.keys() - before.keys():
                raise ValueError('source drift')
            exercise(tree, state, phase)
            if phase == 'candidate':
                mobile(tree)
            if manifest(tree) != before or (phase == 'rollback' and before != original):
                raise ValueError('unexpected test write or incomplete rollback')


def section(source, start, end):
    pos = source.index(start)
    return source[pos:source.index(end, pos)]


def mobile(tree):
    # Reuse only the known demo fixture and B39–41 conversation, not W3-specific node checks.
    old, new = (blob(ref, 'tests/test_broadcast_loopback.cjs') for ref in (BASE, DONOR))
    backend = section(old, b'import socket, uvicorn', b'sock = socket.socket()')
    backend = once(backend, b'buffer = io.BytesIO()', section(new, b'from server.task_focus import TaskFocus',
                   b'buffer = io.BytesIO()') + b"api.node_directory._cpu = lambda: 'CPU 18%'\nbuffer = io.BytesIO()")
    backend += b"""
sock = socket.socket(fileno=0)
uvicorn.Server(uvicorn.Config(api.app, lifespan='on', log_level='error')).run(sockets=[sock])
"""
    frontend = section(old, b'    async function terminal(', b'    for (const device of [parent, pad])')
    frontend += section(new, b'    // Synthetic journal B', b"    console.log('Desktop focus,")
    frontend = once(frontend, b'terminal(room,width,height=820)', b'terminal(room,width,height=820,earlyMode=false)')
    frontend = once(frontend, b'      await page.goto(', b'      if (earlyMode) await withoutDialog(page);\n      await page.goto(')
    unlock = section(old, b'    await pad.evaluate(()=>{\n      document.querySelector(\'#advancedPasscodeInput',
                     b'    for (const device of [parent, pad])').replace(b'pad.', b'early.')
    script = once((ROOT / 'scripts/companion_mobile.cjs.in').read_bytes(), b'    // INSERT SESSION', frontend)
    script = once(script, b'    // INSERT UNLOCK', unlock)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        work = Path(tmp)
        fake = work / 'synthetic'
        fake.mkdir()
        (work / 'mobile.cjs').write_bytes(script)
        cmd = sandbox(tree, fake, 'candidate')
        for key, value in {'HOME':'/fixture', 'XIAOSHU_RUNTIME_DIR':'/fixture', 'XIAOSHU_DEFAULT_MEMBER_ID':'dad',
                           'XIAOSHU_AB_CLI_BIN':'/bin/false', 'XIAOSHU_ONKYO_HOST':'127.0.0.1',
                           'XIAOSHU_AB_HTTP_URL':'http://127.0.0.1:1'}.items():
            cmd[-2:-2] = ['--setenv', key, value]
        # Browser keeps its own sandbox. The offline app inherits only this ephemeral loopback listener.
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            url = f'http://127.0.0.1:{listener.getsockname()[1]}'
            proc = sp.Popen([*cmd, '-c', backend], stdin=listener)
        try:
            env = {'PATH':'/usr/bin:/bin', 'HOME':tmp, 'NODE_PATH':os.environ.get('NODE_PATH','')}
            sp.run(['/usr/bin/node', work / 'mobile.cjs', url, fake], cwd=tree, env=env, check=True, timeout=100)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=6)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()


def export(files, fallback=None):
    # No arbitrary destination, live data, baseline copies, test scripts or demo receipts.
    if fallback is not None and (files, fallback) != closed_pair():
        raise ValueError('unexpected release pair')
    path = Path(tempfile.mkdtemp(prefix='xs-b43a-' if fallback else 'xs-b42-verified-', dir='/var/tmp'))
    overlay = path / 'overlay'
    for name in (*ORIGINAL, *NEW):
        target = overlay / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(files[name])
    expected = digests(files) if fallback else EXPECTED
    if manifest(overlay) != expected:
        raise ValueError('invalid overlay export')
    record = {'base': BASE, 'parent': PARENT, 'donor': DONOR, 'sha256': expected, 'production': 'HOLD'}
    if fallback:
        for name, data in fallback.items():
            dest = path / 'fallback' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        record['fallback_sha256'] = RETIRED['fallback']
        if manifest(path / 'fallback') != record['fallback_sha256']:
            raise ValueError('invalid fallback export')
        record['aggregate'] = 'retired-both-sides'
    (path / 'manifest.json').write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keep-candidate', action='store_true', help='retain only verified code and manifest')
    parser.add_argument('--retire-aggregate', action='store_true', help='B43-A: keep aggregate closed on both sides')
    args = parser.parse_args()
    if os.geteuid() == 0 or sys.prefix == sys.base_prefix or not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error('run as a non-root user with the project venv and -IB')
    files, fallback = closed_pair() if args.retire_aggregate else (candidate(), None)
    verify(files, fallback)
    if args.keep_candidate:
        print('candidate:', export(files, fallback))
    print('PASS: six-file overlay verified and temporary code rollback completed; production HOLD')


if __name__ == '__main__':
    main()
