"""One source, one inherited socket, no pathname or task selection on the wire."""
from contextlib import contextmanager
import json
import socket
from threading import Lock, Thread

from scripts.freehand_progress import checked


class SignalClient:
    """Broker side. A failed transaction retires the channel, never repeats a read."""
    def __init__(self, peer):
        self.peer = peer
        self.lock = Lock()
        peer.settimeout(1.0)

    def __call__(self):
        with self.lock:
            try:
                self.peer.sendall(b'?')
                raw = self.peer.recv(129)
                if len(raw) > 128:
                    raise ValueError
                return checked(json.loads(raw))
            except (OSError, ValueError, TypeError):
                self.peer.close()
                raise ValueError('work signal unavailable') from None


def _provide(source, read, limit):
    with source:
        try:
            for _ in range(limit):
                if source.recv(2) != b'?':
                    return
                sample = checked(read())
                source.sendall(json.dumps(sample, separators=(',', ':')).encode('ascii'))
        except (OSError, ValueError, TypeError):
            return  # terminal failure, no private diagnostics sent to the broker


@contextmanager
def provide(read, *, limit):
    """Independent trusted controller. Keep the context open only for this pairing."""
    if not callable(read) or type(limit) is not int or not 1 <= limit <= 300:
        raise ValueError('finite foreground scope required')
    source, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    worker = Thread(target=_provide, args=(source, read, limit), daemon=True)
    with peer:
        worker.start()
        try:
            yield peer
        finally:
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            worker.join(timeout=2)
            if worker.is_alive():
                raise RuntimeError('signal reader did not stop')
