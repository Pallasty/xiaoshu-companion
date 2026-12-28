"""One foreground observation via an operator-provisioned SSH alias. No polling."""
import base64
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from server.node_directory import _registry, _unique_object


_QUERY = '''$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne 'Win32NT') { exit 1 }
$agents = @(Get-Process | Where-Object { $_.ProcessName -in 'agent-bridge','agent-bridge.real' })
@{host=[Environment]::MachineName; ab_process=($agents.Count -gt 0)} | ConvertTo-Json -Compress'''


def _probe(host: str) -> bool:
    command = ['ssh', '-T', '-n', '-oStrictHostKeyChecking=yes', '-oBatchMode=yes',
               '-oConnectionAttempts=1', '-oConnectTimeout=5', '-oUpdateHostKeys=no',
               '-oClearAllForwardings=yes', '-oForwardAgent=no', '-oForwardX11=no',
               '-oControlPath=none', '-oPermitLocalCommand=no', '-oRemoteCommand=none',
               host, 'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' +
               base64.b64encode(_QUERY.encode('utf-16-le')).decode('ascii')]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, timeout=10, check=True)
    if result.returncode or len(result.stdout) > 512:
        raise ValueError('invalid reply')
    reply = json.loads(result.stdout, object_pairs_hook=_unique_object)
    if (not isinstance(reply, dict) or set(reply) != {'host', 'ab_process'}
            or not isinstance(reply['host'], str) or reply['host'].lower() != host.lower()
            or type(reply['ab_process']) is not bool):
        raise ValueError('unverified workstation')
    return reply['ab_process']


def _replace(path: Path, record: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(record, out)
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def collect(host: str, node: str, path: Path) -> bool:
    if not re.fullmatch('[A-Za-z][A-Za-z0-9-]{0,47}', host) or not node:
        raise ValueError('expected a named Windows host and AB label')
    folder = path.parent.stat()
    if (not path.is_absolute() or path.is_symlink() or folder.st_uid != os.getuid()
            or folder.st_mode & 0o077):
        raise ValueError('private snapshot directory required')
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path.with_suffix('.lock'), flags, 0o600), 'r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = dict(host=host, node=node, sampled_at=int(time.time()), state='unconfirmed', ab_process=None)
        # Invalidate old success before connecting, including on interruption.
        _replace(path, record)
        try:
            process = _probe(host)
        except (OSError, ValueError, subprocess.SubprocessError, RecursionError):
            return False
        _replace(path, record | {'state': 'verified', 'ab_process': process})
        return True


def main() -> int:
    try:
        registry = Path(os.environ['XIAOSHU_NODE_REGISTRY'])
        path = Path(os.environ['XIAOSHU_WINDOWS_SNAPSHOT'])
        if path.name != 'windows-snapshot.json' or path.resolve() == registry.resolve():
            raise ValueError('dedicated snapshot path required')
        host, _, _, node = _registry(registry)['windows']
        verified = collect(host, node, path)
    except (KeyError, OSError, ValueError, RecursionError):
        print('Windows snapshot configuration or output unavailable')
        return 2
    print('Windows identity verified' if verified else 'Windows identity unconfirmed')
    return 0 if verified else 1


if __name__ == '__main__':
    raise SystemExit(main())
