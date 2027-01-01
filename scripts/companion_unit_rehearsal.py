"""B43-B: exercise two fixed release trees under temporary user services. No installer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_companion_candidate as candidate


MANIFEST = '37fa08d5e9bc4e275970abe23996575de4d789ab2725d228d6c83f60446d5e3b'
PROBE = '''
import os, socket
from pathlib import Path
assert {n for _, n in socket.if_nameindex()} == {'lo'}
assert not Path('/home').exists() and not Path('/run/user').exists()
assert 'SSH_AUTH_SOCK' not in os.environ
assert os.statvfs('/app').f_flag & os.ST_RDONLY
from fastapi.testclient import TestClient
from server import app
from server.household_store import HouseholdStore
phase = os.environ['PHASE']
assert Path('server/task_results.py').exists() == (phase == 'upgrade')
with TestClient(app.app) as client:
    assert client.get('/').status_code == 200
    token = app.RUNTIME.issue_advanced_token('fixture')[0]
    path = '/api/parent/node_tasks'
    assert client.get(path, headers={'X-Advanced-Token':token}).status_code == 410
    db = HouseholdStore(Path('/fixture/demo.db'))
    assert db.get_setting('stage') == {'guard':'', 'upgrade':'guard', 'fallback':'upgrade'}[phase]
    db.set_setting('stage', phase)
    print('PASS:', phase, 'lifespan, HTTP 410, synthetic continuity')
'''


def run(tree, state, stage):
    cmd = candidate.sandbox(tree, state, stage)
    # Reuse the existing restricted root; the only shared writable path is disposable.
    for key, value in {'XIAOSHU_RUNTIME_DIR': '/fixture', 'XIAOSHU_HOUSEHOLD_DB': '/fixture/demo.db',
                       'XIAOSHU_AB_DB': '/fixture/family/state.db', 'XIAOSHU_AB_CLI_BIN': '/bin/false'}.items():
        cmd[-2:-2] = ['--setenv', key, value]
    subprocess.run(['/usr/bin/systemd-run', '--user', '--wait', '--pipe', '--collect', '--quiet',
                    '-p', 'NoNewPrivileges=yes', '-p', 'Restart=no', '-p', 'RuntimeMaxSec=60',
                    '-p', 'UnsetEnvironment=SSH_AUTH_SOCK', '--', *cmd, '-c', PROBE],
                   check=True, timeout=80)


def main():
    if (len(sys.argv) != 1 or os.geteuid() == 0 or sys.prefix == sys.base_prefix
            or not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__):
        raise SystemExit('run with the project venv as non-root using -IB')
    upgrade, guard = candidate.closed_pair()
    record = dict(base=candidate.BASE, parent=candidate.PARENT, donor=candidate.DONOR,
                  sha256=candidate.digests(upgrade), fallback_sha256=candidate.digests(guard),
                  production='HOLD', aggregate='retired-both-sides')
    encoded = (json.dumps(record, sort_keys=True, indent=2) + '\n').encode()
    if hashlib.sha256(encoded).hexdigest() != MANIFEST:
        raise ValueError('not the approved B43-A pair')
    with tempfile.TemporaryDirectory(prefix='xs-units-', dir='/tmp') as tmp:
        root = Path(tmp)
        state = root / 'fixture'
        state.mkdir()
        releases = {}
        for label, files in [('guard', guard), ('upgrade', upgrade)]:
            tree = root / label
            candidate.prepare(tree)
            original = candidate.manifest(tree)
            for name, content in files.items():
                (tree / name).write_bytes(content)
            releases[label] = tree, original | candidate.digests(files)
        for stage in ('guard', 'upgrade', 'fallback'):
            tree, expected = releases['upgrade' if stage == 'upgrade' else 'guard']
            if candidate.manifest(tree) != expected:
                raise ValueError('release drift')
            run(tree, state, stage)
            if candidate.manifest(tree) != expected:
                raise ValueError('runtime changed code')
    print('PASS: temporary services only; production HOLD')


if __name__ == '__main__':
    main()
