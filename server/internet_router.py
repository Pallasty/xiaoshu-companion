"""One operator-configured EdgeOS SSH destination; no caller-supplied commands."""
import asyncio
import os
from pathlib import Path
import stat
import subprocess
import re

_STATUS = "awk '{print int($1)}' /proc/uptime; awk '$2==\"00000000\"{ok=1}END{print ok ? 1 : 0}' /proc/net/route"
_REBOOT = 'sudo -n /sbin/reboot'


def isolated_options():
    """Dedicated router agent only. Never use the collector or operator identity."""
    folder = Path(os.environ.get('XIAOSHU_ROUTER_VIEW', ''))
    if (not folder.is_absolute() or not re.fullmatch(r'/[A-Za-z0-9_./-]+', str(folder))
            or folder.resolve(strict=True) != folder or not os.statvfs(folder).f_flag & os.ST_RDONLY
            or {item.name for item in folder.iterdir()} != {'router.pub', 'known_hosts', 'agent.sock'}):
        raise ValueError('router view unavailable')
    agent, public, hosts = (folder / name for name in ('agent.sock', 'router.pub', 'known_hosts'))
    for item in (folder, agent, public, hosts):
        info = item.lstat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError('invalid router view ownership')
        if item == agent and not stat.S_ISSOCK(info.st_mode):
            raise ValueError('missing router agent')
        if item in (public, hosts) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not 0 < info.st_size <= 4096 or not os.statvfs(item).f_flag & os.ST_RDONLY):
            raise ValueError('invalid router public file')
    target = os.environ['XIAOSHU_ROUTER_SSH'].split('@')[-1]
    for file in (public, hosts):
        line, = file.read_text().splitlines()
        parts = line.split()
        if file == hosts and (not parts or parts.pop(0) != target):
            raise ValueError('router host mismatch')
        if len(parts) < 2 or parts[0] not in ('ssh-ed25519', 'ssh-rsa', 'ecdsa-sha2-nistp256'):
            raise ValueError('invalid router public file')
        if subprocess.run(['/usr/bin/ssh-keygen', '-lf', '-'], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, timeout=2,
                          input=(' '.join(parts[:2]) + '\n').encode()).returncode:
            raise ValueError('invalid public key')
    return ['-F', '/dev/null', '-oIdentitiesOnly=yes', '-oIdentityAgent=' + str(agent),
            '-i', str(public), '-oUserKnownHostsFile=' + str(hosts),
            '-oGlobalKnownHostsFile=/dev/null', '-oPreferredAuthentications=publickey']


class InternetRouter:
    def __init__(self, target: str = '', *, allow_reboot: bool = False):
        self.target = target if re.fullmatch(r'(?:[\w][\w.-]{0,31}@)?[\w][\w.-]{0,127}', target, re.ASCII) else ''
        self.configured = bool(self.target)
        self._options = []
        self._receipt = None
        self._rehearsal = None
        self.allow_reboot = self.configured and allow_reboot

    @classmethod
    def configured_host(cls):
        view = os.environ.get('XIAOSHU_ROUTER_REHEARSAL_VIEW')
        if view is not None and 'XIAOSHU_ROUTER_RECEIPT' not in os.environ:
            raise RuntimeError('router_receipt_boundary')
        if 'XIAOSHU_ROUTER_RECEIPT' in os.environ:
            from .router_receipt import require_mount
            router = cls()
            router._receipt = Path(os.environ['XIAOSHU_ROUTER_RECEIPT'])
            try:
                if (os.environ.get('XIAOSHU_ROUTER_SSH') or 'XIAOSHU_ROUTER_VIEW' in os.environ
                        or os.environ.get('XIAOSHU_ROUTER_REBOOT', '0') != '0'):
                    raise ValueError
                require_mount(router._receipt)
                if view is not None:
                    from . import router_executor
                    router._rehearsal = Path(view)
                    router_executor.require_mount(router._rehearsal)
                    if router._receipt.parent == router._rehearsal or 'SSH_AUTH_SOCK' in os.environ:
                        raise ValueError
            except (ValueError, OSError, RuntimeError):
                raise RuntimeError('router_receipt_boundary') from None
            router.configured = True
            return router
        router = cls(os.getenv('XIAOSHU_ROUTER_SSH', ''),
                     allow_reboot=os.getenv('XIAOSHU_ROUTER_REBOOT') == '1')
        if router.configured and 'XIAOSHU_ROUTER_VIEW' in os.environ:
            router._options = isolated_options()
        return router

    async def _ssh(self, command: str) -> bytes:
        if self._receipt is not None or not self.configured or command not in (_STATUS, _REBOOT):
            raise ValueError('invalid router request')
        proc = await asyncio.create_subprocess_exec(
            '/usr/bin/ssh', *self._options, '-nT', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
            '-oUpdateHostKeys=no', '-oClearAllForwardings=yes', '-oForwardAgent=no',
            '-oControlPath=none', '-oConnectTimeout=3', '-oConnectionAttempts=1',
            self.target, command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            async with asyncio.timeout(4):
                output = await proc.stdout.read(512)
                await proc.wait()
                output += await proc.stdout.read(512)
                if proc.returncode or len(output) >= 512:
                    raise OSError('router unavailable')
                return output
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    def rehearsal_endpoint(self):
        if self._rehearsal is not None:
            from . import router_executor, router_receipt
            try:
                if router_receipt.read(self._receipt):
                    return router_executor.endpoint(self._rehearsal)
            except (OSError, ValueError, RuntimeError):
                pass
        return None

    async def status(self) -> dict:
        result = {'configured': self.configured, 'reachable': None,
                  'reboot_requires_confirmation': self.allow_reboot}
        if self._receipt is not None:
            from .router_receipt import read
            result.update(await asyncio.to_thread(read, self._receipt))
            if self._rehearsal is not None:
                result['rehearsal_available'] = bool(result['reachable'] and self.rehearsal_endpoint())
            return result
        if self.configured:
            try:
                data = await self._ssh(_STATUS)
                match = re.fullmatch(rb'(\d{1,12})\n([01])\n?', data)
                if match:
                    result.update(reachable=True, uptime_s=int(match[1]), default_route=match[2] == b'1')
            except OSError:
                pass  # Neither SSH timeouts nor authentication failures prove an outage.
        return result

    async def reboot(self) -> str:
        if not self.allow_reboot:
            return 'disabled'
        try:
            await self._ssh(_REBOOT)
            return 'submitted'  # Not proof that the device has come back up.
        except OSError:
            return 'unknown'
