"""One operator-configured EdgeOS SSH destination; no caller-supplied commands."""
import asyncio
import os
import re

_STATUS = "awk '{print int($1)}' /proc/uptime; awk '$2==\"00000000\"{ok=1}END{print ok ? 1 : 0}' /proc/net/route"
_REBOOT = 'sudo -n /sbin/reboot'


class InternetRouter:
    def __init__(self, target: str = '', *, allow_reboot: bool = False):
        self.target = target if re.fullmatch(r'(?:[\w][\w.-]{0,31}@)?[\w][\w.-]{0,127}', target, re.ASCII) else ''
        self.configured = bool(self.target)
        self.allow_reboot = self.configured and allow_reboot

    @classmethod
    def configured_host(cls):
        return cls(os.getenv('XIAOSHU_ROUTER_SSH', ''),
                   allow_reboot=os.getenv('XIAOSHU_ROUTER_REBOOT') == '1')

    async def _ssh(self, command: str) -> bytes:
        if not self.configured or command not in (_STATUS, _REBOOT):
            raise ValueError('invalid router request')
        proc = await asyncio.create_subprocess_exec(
            '/usr/bin/ssh', '-nT', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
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

    async def status(self) -> dict:
        result = {'configured': self.configured, 'reachable': None,
                  'reboot_requires_confirmation': self.allow_reboot}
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
