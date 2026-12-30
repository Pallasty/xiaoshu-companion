"""Rehearse two Git releases using only newly allocated synthetic state (Linux)."""
import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess as sp
import sysconfig
import tarfile
import tempfile
import time

from server import presence_view
from .verify_router_boundary import sandbox

BASE = '68600ebe5e3d94513ccb59699a9367cc500be649'
FILES = ('server', 'web', 'tests/conftest.py', 'scripts/migrate_family_memory.py')


def git(*args):
    return sp.check_output(['git', *args], cwd=Path(__file__).resolve().parents[1])


def release(tree, directory):
    if not re.fullmatch('[0-9a-f]{40}', tree):
        raise ValueError('full local Git object id required')
    listing = git('ls-tree', '-r', '-z', tree, '--', *FILES)
    objects = {}
    for record in listing.rstrip(b'\0').split(b'\0'):
        header, name = record.split(b'\t', 1)
        mode, kind, oid = header.split()
        assert mode == b'100644' and kind == b'blob'
        objects[name.decode()] = oid.decode()
    directory.mkdir(mode=0o700)
    with tarfile.open(fileobj=io.BytesIO(git('archive', tree, '--', *FILES))) as archive:
        assert all(item.isdir() or item.isfile() for item in archive)
        archive.extractall(directory, filter='data')
    assert {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()} == set(objects)
    for name, oid in objects.items():
        data = (directory / name).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False).hexdigest() == oid
    assets = sum(name.startswith(('server/', 'web/')) for name in objects)
    print(f'{tree[:10]}: verified {assets} server/web blobs plus two fixture dependencies', flush=True)


def snapshot(source, dest):
    """Only called with quiesced disposable fixture directories. Never overwrite state."""
    dest.mkdir(mode=0o700)
    for name in ('household.db', 'family.db'):
        path = dest / name
        with closing(sqlite3.connect((source / name).as_uri() + '?mode=ro', uri=True)) as src:
            with closing(sqlite3.connect(path)) as db:
                src.backup(db)
                assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
                assert db.execute('PRAGMA foreign_key_check').fetchall() == []
        path.chmod(0o600)


def write(path, obj):
    path.write_text(json.dumps(obj))
    path.chmod(0o600)


def fixtures(root):
    stamp = int(time.time())
    for name in ('state', 'profiles', 'windows', 'router', 'freehand'):
        (root / name).mkdir(mode=0o700)
    (root / 'presence/view').mkdir(parents=True, mode=0o700)
    profiles = root / 'profiles'
    write(profiles / 'nodes.json', {'windows': dict(host='demo-win', ab_node='sample-ab')})
    with closing(sqlite3.connect(root / 'presence.db')) as db:
        db.execute('CREATE TABLE agent_presence(node TEXT,last_heartbeat_at INTEGER)')
        db.execute('INSERT INTO agent_presence VALUES(?,?)', ('sample-ab', stamp))
        db.commit()
    write(profiles / 'media.json', dict(captured_at=stamp, items=[dict(profile='apple_tv3', room='客厅')]))
    journal = root / 'freehand/sessions/20261227-111111-abcdef'
    (journal / 'log').mkdir(parents=True)
    write(journal / 'session.json', dict(id=journal.name, cwd='/demo', title='fixture', interactive=True))
    write(journal / 'log/journal.jsonl', dict(kind='user', text='synthetic'))
    clock = dict(received_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                 boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    write(root / 'windows/windows-node.json', dict(schema='ab.windows.binding.v1', host='demo-win',
          binding='1' * 32, pin='SHA256:' + 'x' * 43, state='fresh', resources_v1={'cpu_pct': 24}, **clock))
    write(root / 'router/router-status.json', dict(uptime_s=123, default_route=True, **clock))


def probe(root, phase):
    candidate = phase in ('invalid', 'upgrade', 'degraded')
    build = root / ('candidate' if candidate else 'baseline')
    state = root / ('restored' if phase == 'restore' else 'state')
    cli = (Path.home() / '.local/bin/agent-cli').resolve(strict=True)
    cmd = sandbox(source=build) + ['--bind', str(state), '/state', '--ro-bind', str(cli), '/bin-agent',
                                  '--ro-bind', sysconfig.get_path('purelib'), '/packages',
                                  '--ro-bind', str(Path(__file__).with_name('release_probe.py')), '/probe.py']
    if candidate:
        cmd += ['--ro-bind', str(root / 'presence/view'), '/run/presence']
    elif (root / 'presence.db').exists():
        cmd += ['--ro-bind', str(root / 'presence.db'), '/run/legacy.db']
    for name in ('profiles', 'freehand', 'windows', 'router'):
        if phase == 'degraded' and name == 'freehand':
            continue
        flag = '--bind' if phase == 'invalid' and name == 'windows' else '--ro-bind'
        cmd += [flag, str(root / name), '/run/' + name]
    sp.run(cmd + ['/python/bin/python3', '-I', '-S', '-B', '-u', '/probe.py', phase], check=True, timeout=42)


def run(candidate):
    with tempfile.TemporaryDirectory(prefix='xs-release-') as folder:
        root = Path(folder)
        release(BASE, root / 'baseline')
        release(candidate, root / 'candidate')
        fixtures(root)
        probe(root, 'seed')
        snapshot(root / 'state', root / 'backup')
        before = {p.name: p.read_bytes() for p in (root / 'state').iterdir()}
        presence_view.publish(root / 'presence', root / 'presence.db', root / 'profiles/nodes.json')
        probe(root, 'invalid')
        assert before == {p.name: p.read_bytes() for p in (root / 'state').iterdir()}
        probe(root, 'upgrade')
        write(root / 'windows/windows-node.json', {'schema': 'ab.windows.binding.v1', 'state': 'revoked'})
        write(root / 'router/router-status.json', {})
        (root / 'presence.db').unlink()
        try:
            presence_view.publish(root / 'presence', root / 'presence.db', root / 'profiles/nodes.json')
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('missing source accepted')
        probe(root, 'degraded')
        probe(root, 'rollback')
        snapshot(root / 'backup', root / 'restored')
        probe(root, 'restore')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', help='reviewed local commit/tree, default HEAD')
    args = parser.parse_args()
    if not __debug__ or os.geteuid() == 0:
        raise SystemExit('run unprivileged with assertions enabled')
    os.umask(0o077)
    run(args.candidate or git('rev-parse', 'HEAD').decode().strip())
