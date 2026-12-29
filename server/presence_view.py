"""One mapped AB heartbeat, independent of Windows resources and family memory."""
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import time
from contextlib import closing

BOOT = Path('/proc/sys/kernel/random/boot_id')
NAME = 'presence.json'


def now_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def wall():
    return int(time.time())


def private(folder):
    info = folder.lstat()
    if (not folder.is_absolute() or folder.resolve(strict=True) != folder or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError('private directory required')


def mounted():
    folder = Path(os.environ['XIAOSHU_PRESENCE_VIEW'])
    private(folder)
    path = folder / NAME
    info = path.lstat()
    if ('XIAOSHU_PRESENCE_DB' in os.environ or set(folder.iterdir()) != {path}
            or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600 or not 0 < info.st_size <= 1024
            or not all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (folder, path))):
        raise ValueError('invalid presence mount')
    return path


def publish(root: Path, source: Path, registry: Path):
    """One operator-side read. Stage outside the Web mount on the same filesystem."""
    private(root)
    with (root / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _publish(root, source, registry)


def _publish(root: Path, source: Path, registry: Path):
    folder = root / 'view'
    private(folder)
    path = folder / NAME
    if set(folder.iterdir()) - {path} or source.resolve() == path:
        raise ValueError('dedicated view required')

    def replace(data):
        with tempfile.NamedTemporaryFile(dir=root, mode='w', delete=False) as out:
            try:
                json.dump(data, out)
                out.flush()
                os.replace(out.name, path)
            finally:
                Path(out.name).unlink(missing_ok=True)

    replace({})
    from .node_directory import _registry
    node = _registry(registry)['windows'][3]
    if not node:
        raise ValueError('invalid binding')
    if not source.is_absolute() or not stat.S_ISREG(source.lstat().st_mode):
        raise OSError('invalid source')
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=0.4)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        stamp, = db.execute('SELECT MAX(last_heartbeat_at) FROM agent_presence WHERE node COLLATE BINARY=?',
                            (node,)).fetchone()
    checked = wall()
    if stamp is not None and (type(stamp) is not int or not 0 <= stamp <= checked):
        raise ValueError('invalid heartbeat')
    replace(dict(node=node, heartbeat=stamp or 0, checked=checked, received_ns=now_ns(),
                 boot_id=BOOT.read_text().strip()))


def read(node, now):
    from .node_directory import _private, _unique_object
    data = json.loads(_private(mounted()), object_pairs_hook=_unique_object)
    if (not isinstance(data, dict) or set(data) != {'node', 'heartbeat', 'checked', 'received_ns', 'boot_id'}
            or data['node'] != node or data['boot_id'] != BOOT.read_text().strip()
            or any(type(data[k]) is not int for k in ('heartbeat', 'checked', 'received_ns'))
            or not 0 <= data['heartbeat'] <= data['checked'] <= now or data['received_ns'] <= 0):
        raise ValueError('invalid projection')
    elapsed = now_ns() - data['received_ns']
    if elapsed < 0:
        raise ValueError('future projection')
    if (elapsed > 60_000_000_000 or now - data['checked'] > 60
            or (data['heartbeat'] and (data['checked'] - data['heartbeat']) * 10**9 + elapsed > 60_000_000_000)):
        return 'AB 心跳已过期'
    if not data['heartbeat']:
        return 'AB 无匹配心跳'
    age = max(now - data['heartbeat'], data['checked'] - data['heartbeat'] + elapsed // 10**9)
    return 'AB 心跳已过期' if age > 60 else f'AB 心跳有效（{age} 秒前）'
