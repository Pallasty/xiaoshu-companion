"""One-way EdgeOS status, never credentials or a channel for actions."""
import json
import os
from pathlib import Path
import stat
import tempfile
import time

NAME = 'router-status.json'
BOOT = Path('/proc/sys/kernel/random/boot_id')


def now_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def _directory(path):
    folder = path.parent
    info = folder.lstat()
    if (not path.is_absolute() or path.name != NAME or folder.resolve() != folder
            or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError('invalid status directory')


def require_mount(path):
    _directory(path)
    if (not os.statvfs(path.parent).f_flag & os.ST_RDONLY
            or any(file != path for file in path.parent.iterdir())):
        raise ValueError('invalid router status mount')


def _valid(data):
    return (type(data.get('uptime_s')) is int and 0 <= data['uptime_s'] < 10**12
            and type(data.get('default_route')) is bool)


def write(path, status):
    _directory(path)
    record = {}
    if status.get('reachable') is True and _valid(status):
        record = dict(uptime_s=status['uptime_s'], default_route=status['default_route'],
                      boot_id=BOOT.read_text().strip(), received_ns=now_ns())
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as out:
        try:
            json.dump(record, out)
            out.flush()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def read(path):
    from .node_directory import _private, _unique_object
    try:
        require_mount(path)
        data = json.loads(_private(path), object_pairs_hook=_unique_object)
        if (type(data) is dict and set(data) == {'boot_id', 'received_ns', 'uptime_s', 'default_route'}
                and data['boot_id'] == BOOT.read_text().strip() and _valid(data)
                and type(data['received_ns']) is int and data['received_ns'] > 0
                and 0 <= now_ns() - data['received_ns'] <= 60_000_000_000):
            return dict(reachable=True, uptime_s=data['uptime_s'], default_route=data['default_route'])
    except (ValueError, OSError, RuntimeError):
        pass
    return {}
