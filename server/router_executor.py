"""Linux rehearsal protocol. No real command, SSH identity or operator token."""
import hashlib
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
    if (not re.fullmatch(r'v2-[0-9a-f]{32}\.sock', path.name) or not stat.S_ISSOCK(info.st_mode)
            or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1):
        raise ValueError('invalid rehearsal endpoint')
    return path


def same_user(peer):
    _, uid, _ = struct.unpack('3i', peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    return uid == os.geteuid()


def generation(path):
    return path.stem.removeprefix('v2-')


def request_id(ticket):
    # Correlate both phases without disclosing the parent confirmation ticket.
    return hashlib.sha256(ticket.encode('ascii')).hexdigest()[:32]


def reference(generation_id, request):
    # Human correlation only; never accepted as a permission on the socket.
    return hashlib.sha256(f'{generation_id}:{request}'.encode('ascii')).hexdigest()[:12]


def frame(path, phase, request):
    return f'{phase}-v2:{generation(path)}:{request}'.encode('ascii')


def receive(peer, limit):
    data, ancillary, flags, _ = peer.recvmsg(limit + 1)
    if ancillary or flags or len(data) > limit:
        raise ValueError('invalid packet')
    return data


def exchange(path, packet):
    try:
        if endpoint(path.parent) == path:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
                peer.settimeout(2)
                peer.connect(str(path))
                if same_user(peer) and peer.send(packet) == len(packet):
                    return receive(peer, 9)
    except (OSError, RuntimeError, ValueError):
        pass
    return b''


def propose(path: Path, request: str) -> bool:
    return exchange(path, frame(path, 'propose', request)) == b'pending'


def submit(path: Path, request: str) -> str:
    """Never retry, and never accept a live-operation response."""
    response = exchange(path, frame(path, 'simulate', request))
    return {b'simulated': 'simulated', b'rejected': 'rejected'}.get(response, 'unknown')
