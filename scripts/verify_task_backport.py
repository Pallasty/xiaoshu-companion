"""B36: exercise a pinned two-file task summary backport, never a deployment command."""
import hashlib
import io
import os
from pathlib import Path
import subprocess as sp
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = '68600ebe5e3d94513ccb59699a9367cc500be649'
SUMMARY = 'ff79fcf126a88b739a1a1cd697a3ede8b508c7d7'
TARGETS = ('server/app.py', 'web/app.js')
EXPECTED = {
    'server/app.py': '88145665e991c849321f31f63fe952e91530f7f7305de85545b4328911cc17d3',
    'web/app.js': 'e94df415ea4f547082afee231affd11dfe1a46d808cbfba742b132522e82f093',
}
START = b'@app.get("/api/parent/node_tasks")'
END = b'@app.get("/api/household/history")'
OWNER_EXPECTED = {
    'server/app.py': '635c90a812653ad7ebabb166b02f2c98f592da338e36c5d43877c090f2352df1',
    'web/app.js': 'aeefa06d18a64426b9d4a04269c2b5a1e2ed2b7a6e3b0972e3ec7d2bfb14c714',
}
TESTS = ('tests/conftest.py', 'tests/test_daily_readonly_role_workflows.py',
         'tests/test_advanced_config_gate.py', 'tests/test_home_operations.py',
         'tests/test_broadcast_delivery.py', 'tests/test_home_operations.cjs')


def git(*args, data=None):
    return sp.check_output(['/usr/bin/git', '--no-replace-objects', '--no-lazy-fetch', *args],
                           cwd=ROOT, input=data, timeout=30)


def blob(commit, path):
    return git('cat-file', 'blob', f'{commit}:{path}')


def backport(source):
    if source != {p: blob(BASE, p) for p in TARGETS}:
        raise ValueError('not the pinned baseline')
    old = source['server/app.py']
    new = blob(SUMMARY, 'server/app.py')
    # Legacy has no TaskClient. Use exactly the direct, threaded branch of member_call.
    call = b'await member_call(RUNTIME, grant, query_node_tasks, limit=limit)'
    route = new[new.index(START):new.index(END)]
    if route.count(call) != 1:
        raise ValueError('unexpected task adapter')
    route = route.replace(call, b'await asyncio.to_thread(query_node_tasks, limit=limit)')
    server = old[:old.index(START)] + route + old[old.index(END):]

    # Only replace the task panel and its lock/unlock hooks. Keep the old router UI.
    web = source['web/app.js']
    donor = blob(SUMMARY, 'web/app.js')
    for first, after in ((b'  const nodeTasksList =', b'  const agentPolicyEditor ='),
                         (b'  function renderParentWorkspacePanel()', b'  async function saveAgentPolicy()'),
                         (b'  function lockAdvancedConfig(', b'  function selectAdvTargetMember(')):
        web = web[:web.index(first)] + donor[donor.index(first):donor.index(after)] + web[web.index(after):]
    return {'server/app.py': server, 'web/app.js': web}


def owner_candidate(source):
    candidate = backport(source)
    server, web = (candidate[p] for p in TARGETS)
    route = (ROOT / 'scripts/owner_summary_route.py.in').read_bytes()
    view = (ROOT / 'scripts/owner_summary_view.js.in').read_bytes()
    return {
        'server/app.py': server[:server.index(START)] + route + b'\n\n' + server[server.index(END):],
        'web/app.js': web[:web.index(b'  function heartbeatAge(')] + view + b'\n'
                      + web[web.index(b'  async function saveAgentPolicy()'):],
    }


def materialize(directory, owner):
    # Fixed public source trees only. No worktree exports, filters, links or submodules.
    listing = git('ls-tree', '-r', '-z', BASE, '--', 'server', 'web', *TESTS,
                  'tests/test_phase1_workflow_boundaries.py')
    objects = {}
    for entry in listing.rstrip(b'\0').split(b'\0'):
        meta, name = entry.split(b'\t', 1)
        path = Path(name.decode())
        if not meta.startswith(b'100644 blob ') or path.is_absolute() or '..' in path.parts:
            raise ValueError('unexpected source entry')
        objects[path] = meta.split()[2]
    stream = io.BytesIO(git('cat-file', '--batch', data=b''.join(oid + b'\n' for oid in objects.values())))
    for path, oid in objects.items():
        actual, kind, size = stream.readline().split()
        content = stream.read(int(size))
        identity = hashlib.sha1(b'blob ' + size + b'\0' + content, usedforsecurity=False).hexdigest()
        if actual != oid or kind != b'blob' or identity != oid.decode() or stream.read(1) != b'\n':
            raise ValueError('incomplete Git object')
        dest = directory / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    (directory / 'tests/test_node_task_summary.cjs').write_bytes(blob(SUMMARY, 'tests/test_node_task_summary.cjs'))
    (directory / 'tests/test_transition.py').write_bytes((ROOT / 'scripts/task_backport_probe.py').read_bytes())


    if owner:
        probe = (ROOT / 'scripts/owner_summary_probe.py.in').read_bytes()
        (directory / 'tests/test_owner.py').write_bytes(probe)
        browser = directory / 'tests/test_node_task_summary.cjs'
        setup, marker, _ = browser.read_bytes().partition(b'    const empty =')
        if not marker:
            raise ValueError('missing B35 offline browser fixture')
        browser.write_bytes(setup + (ROOT / 'scripts/owner_summary_browser.cjs.in').read_bytes())


def manifest(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob('*') if p.is_file()}


def exercise(directory, state, phase, owner):
    print(phase, flush=True)
    # The only writable shared mount between phases is this disposable fixture directory.
    python = Path(sys.base_prefix).resolve()
    binary = Path(sys.executable).resolve().relative_to(python)
    sp.run(['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
            '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin', '--symlink', 'usr/lib', '/lib',
            '--symlink', 'usr/lib64', '/lib64', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
            '--ro-bind', python, '/python', '--ro-bind', sysconfig.get_path('purelib'), '/packages',
            '--setenv', 'PYTHONPATH', '/packages', '--ro-bind', directory, '/app', '--bind', state, '/fixture', '--chdir', '/app',
            '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'PHASE', phase,
            '--setenv', 'OWNER_TEST', '1' if owner else '0',
            '--setenv', 'XIAOSHU_SKIP_WARMUP', '1', Path('/python') / binary, '-B', '-m', 'pytest', '-q',
            '-p', 'no:cacheprovider', '--tb=short', 'tests/test_transition.py',
            *(['tests/test_owner.py'] if owner and phase == 'candidate' else []),
            *[t for t in TESTS if '/test_' in t and t.endswith('.py')]], check=True, timeout=120)
    # Browser fixtures use local assets and intercepted requests, never the live app.
    with tempfile.TemporaryDirectory() as home:
        env = {'PATH': '/usr/bin:/bin', 'HOME': home, 'NODE_PATH': os.environ.get('NODE_PATH', '')}
        for test in ['test_home_operations.cjs'] + (['test_node_task_summary.cjs'] if phase == 'candidate' else []):
            sp.run(['/usr/bin/node', 'tests/' + test], cwd=directory, env=env, check=True, timeout=60)


def main():
    owner = sys.argv[1:] == ['--owner-summary']
    if (len(sys.argv) != 1 and not owner) or os.geteuid() == 0 or sys.prefix == sys.base_prefix:
        raise SystemExit('Use a non-root project venv with optional --owner-summary')
    with tempfile.TemporaryDirectory(prefix='xs-task-', dir='/tmp') as tmp:
        directory, state = Path(tmp) / 'tree', Path(tmp) / 'state'
        state.mkdir()
        materialize(directory, owner)
        original = manifest(directory)
        saved = {p: (directory / p).read_bytes() for p in TARGETS}
        candidate = owner_candidate(saved) if owner else backport(saved)
        changed = {p: hashlib.sha256(b).hexdigest() for p, b in candidate.items()}
        if changed != (OWNER_EXPECTED if owner else EXPECTED) or any(original[p] == changed[p] for p in TARGETS):
            raise ValueError('incomplete candidate')
        print('candidate SHA-256:', changed, flush=True)
        # Rehearse rollback from preserved bytes, not a reverse patch or a DB restore.
        js = directory / 'web/app.js'
        base_time = js.stat().st_mtime_ns
        for phase, replacements in [('baseline', {}), ('candidate', candidate), ('rollback', saved)]:
            for path, data in replacements.items():
                (directory / path).write_bytes(data)
            # _asset_version is mtime in seconds; emulate a distinct immutable release directory.
            if replacements:
                stamp = base_time + (1_000_000_000 if phase == 'candidate' else 0)
                os.utime(js, ns=(stamp, stamp))
            expected = original | changed if phase == 'candidate' else original
            if manifest(directory) != expected:
                raise ValueError('unexpected source changes')
            exercise(directory, state, phase, owner)
            if manifest(directory) != expected:
                raise ValueError('source drift during verification')
    print('PASS: isolated code rollback; production HOLD')


if __name__ == '__main__':
    main()
