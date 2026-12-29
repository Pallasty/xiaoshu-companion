"""Isolated test sender, with no command execution or live data access."""
import json
from pathlib import Path
import socket
import sys


def main(role):
    directory = Path('/run/source')
    assert {name for _, name in socket.if_nameindex()} == {'lo'}
    assert {p.name for p in directory.iterdir()} == {'evidence.sock'}
    assert not any(Path(p).exists() for p in ('/fixture', '/run/tasks', '/home', '/run/user'))
    packet = json.loads(sys.stdin.readline())
    if role == 'worker' and packet['event'] == 'exited':
        packet.update(code=0, peak=sorted([12, 27, 8])[-1])
    if role == 'verifier' and packet['event'] == 'checked':
        # Independent fixture calculation: never copy the worker result or its success flag.
        packet.update(peak=max([12, 27, 8]))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(3)
        peer.connect(str(directory / 'evidence.sock'))
        peer.sendall(json.dumps(packet).encode())
        peer.shutdown(socket.SHUT_WR)
        print(peer.makefile('rb').read(32).decode('ascii'))


if __name__ == '__main__':
    if not __debug__ or not sys.flags.isolated or Path(__file__) != Path('/app/scripts/fixture_evidence.py'):
        raise SystemExit('use scripts.verify_task_boundary')
    main(sys.argv[1])
