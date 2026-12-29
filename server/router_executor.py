"""Linux rehearsal protocol. No real command, SSH identity or operator token."""
import os
from pathlib import Path
import re
import socket
import stat
import struct


def private_folder(folder: Path):
    info = folder.lstat()
    if (not folder.is_absolute() or folder.resolve(strict=True) != folder
            or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError('invalid private directory')


def require_mount(view: Path):
    private_folder(view)
    if not os.statvfs(view).f_flag & os.ST_RDONLY:
        raise ValueError('read-only directory required')


def endpoint(view: Path) -> Path:
    require_mount(view)
    path, = view.iterdir()
    info = path.lstat()
    if (not re.fullmatch(r'[0-9a-f]{32}\.sock', path.name) or not stat.S_ISSOCK(info.st_mode)
            or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1):
        raise ValueError('invalid rehearsal endpoint')
    return path


def same_user(peer):
    _, uid, _ = struct.unpack('3i', peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    return uid == os.geteuid()


def frame(path: Path):
    return b'simulate-v1:' + path.stem.encode('ascii')


def receive(peer, expected):
    data, ancillary, flags, _ = peer.recvmsg(len(expected) + 1)
    return not ancillary and not flags and data == expected


def submit(path: Path) -> str:
    """One bounded exchange; even a forged 'submitted' is never success."""
    try:
        if endpoint(path.parent) != path:
            return 'unknown'
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
            peer.settimeout(2)
            peer.connect(str(path))
            if same_user(peer) and peer.send(frame(path)) == len(frame(path)):
                if receive(peer, b'simulated'):
                    return 'simulated'
    except (OSError, RuntimeError, ValueError):
        pass
    return 'unknown'
