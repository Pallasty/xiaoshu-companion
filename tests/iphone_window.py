"""B30 test fixture only: two disposable processes on private Linux loopback."""
import asyncio
from functools import partial
import json
import os
from pathlib import Path
import socket
import ssl
import sys


def require_sandbox():
    if socket.if_nameindex() != [(1, 'lo')] or os.geteuid() == 0:
        raise RuntimeError('unprivileged private loopback required')
    mask, = [s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
             if s.startswith('CapEff:')]
    if int(mask, 16):
        raise RuntimeError('effective capabilities prohibited')


class Window:
    def __init__(self):
        self.children = {}
        self.endpoints = {}
        self.deadline = None
        self._monitor = None
        self._stop = asyncio.Event()

    async def start(self, seconds, trust, pin):
        if type(seconds) is not int or not 1 <= seconds <= 900:
            raise ValueError('invalid rehearsal window')
        if self.deadline is not None or self._stop.is_set():
            raise RuntimeError('single use only')
        require_sandbox()
        self.deadline = asyncio.get_running_loop().time() + seconds
        try:
            async with asyncio.timeout_at(self.deadline):
                for role in ('web', 'dns'):
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable, '-B', __file__, role, env={'PYTHONPATH': os.getcwd(), 'HOME': '/tmp'},
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
                    self.children[role] = proc
                    # Public synthetic material only. EOF is also the shutdown signal.
                    config = [self.deadline, trust, pin] if role == 'web' else [self.deadline]
                    proc.stdin.write(json.dumps(config).encode() + b'\n')
                    ready = await proc.stdout.readline()
                    if not ready:
                        raise RuntimeError('fixture exited before ready')
                    self.endpoints[role] = json.loads(ready)
                if self._stop.is_set() or any(p.returncode is not None for p in self.children.values()):
                    raise RuntimeError('startup interrupted')
        except BaseException:
            await self._reap()
            raise
        self._monitor = asyncio.create_task(self._watch())

    async def _watch(self):
        tasks = [asyncio.create_task(p.wait()) for p in self.children.values()]
        tasks.append(asyncio.create_task(self._stop.wait()))
        try:
            remaining = self.deadline - asyncio.get_running_loop().time()
            await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._reap()

    async def _reap(self):
        for proc in self.children.values():
            proc.stdin.close()
        for proc in self.children.values():
            try:
                await asyncio.wait_for(proc.wait(), 1)
            except TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()

    async def wait(self):
        if self._monitor:
            await asyncio.shield(self._monitor)

    async def stop(self):
        self._stop.set()
        await self.wait()


async def worker(role, deadline, trust=None, pin=None):
    from scripts import iphone_lan as lan, iphone_dot as dot
    from cryptography.hazmat.primitives import serialization
    from cryptography.x509.oid import ExtendedKeyUsageOID
    from test_iphone_lan import issue, load_pair

    require_sandbox()
    loop = asyncio.get_running_loop()
    if not 0 < deadline - loop.time() <= 900 or role not in ('web', 'dns'):
        raise ValueError('invalid fixture')
    web = role == 'web'
    name = lan.HOST if web else 'resolver.invalid'
    ca = issue('Ephemeral test issuer')
    ctx = lan.server_context(trust) if web else ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    load_pair(ctx, issue(name, ExtendedKeyUsageOID.SERVER_AUTH, ca))
    stop = asyncio.Event()
    loop.add_reader(sys.stdin.fileno(), stop.set)
    if web:
        trial = lan.Trial()
        port = await trial.start(ctx)
        close = trial.revoke
    else:
        callback = partial(dot.serve_one, cutoff=deadline)
        server = await asyncio.start_server(callback, '127.0.0.1', 0, ssl=ctx,
                                            ssl_handshake_timeout=2, ssl_shutdown_timeout=1)
        port = server.sockets[0].getsockname()[1]
        close = server.close
    try:
        if loop.time() >= deadline or port < 1024:
            raise RuntimeError('invalid startup')
        if web:
            trial.approve(bytes.fromhex(pin), 900, cutoff=deadline)
        print(json.dumps([port, ca[0].public_bytes(serialization.Encoding.PEM).decode()]), flush=True)
        loop.call_at(deadline, stop.set)
        await stop.wait()
    finally:
        close()
        loop.remove_reader(sys.stdin.fileno())


if __name__ == '__main__':
    asyncio.run(worker(sys.argv[1], *json.loads(sys.stdin.buffer.readline(8192))))
