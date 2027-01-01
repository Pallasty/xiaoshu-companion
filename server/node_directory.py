"""Parent-only node snapshots. Registered addresses are labels, never probe targets."""
from __future__ import annotations

import asyncio
from contextlib import closing
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import time

import httpx

_PROFILES = {
    'local': ('家庭智能主机', ['本机', '当前节点']),
    'windows': ('Windows 工作站', ['电脑', '工作站']),
    'automation': ('家庭自动化主机', ['HA', 'Home Assistant']),
    'laptop': ('笔记本电脑', ['移动工作站']),
    'iphone6s': ('iPhone 6s', ['移动卫星', 'iphone6s']),
}
_LAN = tuple(map(ipaddress.IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))


def _private(path: Path) -> bytes:
    if not path.is_absolute():
        raise ValueError('absolute path required')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError('private file required')
        data = f.read(4097)
        if len(data) > 4096:
            raise ValueError('file too large')
        return data


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate field')
    return result


def _registry(path: Path) -> dict:
    data = json.loads(_private(path), object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or not data:
        raise ValueError('invalid registry')
    result = {}
    seen = set()
    for profile, record in data.items():
        if (profile not in _PROFILES or not isinstance(record, dict)
                or set(record) - {'host', 'addresses', 'management_ip', 'ab_node'}):
            raise ValueError('invalid profile')
        host = record.get('host', '')
        if not isinstance(host, str) or (host and not re.fullmatch('[a-zA-Z0-9-]{1,48}', host)):
            raise ValueError('invalid host label')
        routes = record.get('addresses', [])
        if not isinstance(routes, list) or len(routes) > 8 or not all(isinstance(a, str) for a in routes):
            raise ValueError('invalid addresses')
        management = record.get('management_ip')
        if 'management_ip' in record and (profile not in ('local', 'windows')
                or not isinstance(management, str) or management in routes):
            raise ValueError('invalid management address')
        node = record.get('ab_node')
        if 'ab_node' in record and (profile != 'windows' or not isinstance(node, str)
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,96}', node)):
            raise ValueError('invalid presence binding')
        all_addresses = routes + ([management] if management is not None else [])
        for address in all_addresses:
            ip = ipaddress.IPv4Address(address)
            if not any(ip in block for block in _LAN) or address in seen:
                raise ValueError('invalid or ambiguous address')
        result[profile] = (host, list(dict.fromkeys(routes)), management, node)
        seen.update(all_addresses)
    return result


def _cpu_ticks():
    ticks = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def _cpu():
    total, idle = _cpu_ticks()
    time.sleep(0.12)
    end, rest = _cpu_ticks()
    if end <= total or not 0 <= rest - idle <= end - total:
        raise ValueError('invalid interval')
    return f'CPU {1 - (rest - idle) / (end - total):.0%}'


def _memory():
    fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    free, total = (int(fields[k].split()[0]) / 2**20 for k in ('MemAvailable', 'MemTotal'))
    return f'内存可用 {free:.1f}/{total:.1f} GiB'


def _disk():
    disk = shutil.disk_usage(Path(__file__).parent)
    return f'应用盘可用 {disk.free / 2**30:.1f}/{disk.total / 2**30:.1f} GiB'


def _uptime():
    minutes = int(float(Path('/proc/uptime').read_text().split()[0])) // 60
    return f'运行 {minutes // 60} 小时 {minutes % 60} 分钟'


def _resources():
    parts = []
    for sample in (_cpu, _memory, _disk, _uptime):
        try:
            parts.append(sample())
        except (OSError, ValueError, IndexError, KeyError, OverflowError):
            continue
    for card in sorted(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_total')):
        try:
            total = int(card.read_text())
            used = int(card.with_name('mem_info_vram_used').read_text())
            busy = int(card.with_name('gpu_busy_percent').read_text())
            if 0 <= used <= total and total > 0 and 0 <= busy <= 100:
                parts.append(f'GPU {card.parent.parent.name[4:]} {busy}% · 显存可用 '
                             f'{(total - used) / 2**30:.1f}/{total / 2**30:.1f} GiB')
        except (OSError, ValueError):
            continue
    return parts or ['资源未确认']


async def _proxy_status() -> str:
    key = _private(Path.home() / '.xiaoshu-ha' / 'client.key').decode('ascii').strip()
    if not re.fullmatch('[0-9a-f]{64}', key):
        raise ValueError('invalid key')
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=1.0) as client:
        async with client.stream('GET', 'http://127.0.0.1:18123/healthz',
                                 headers={'Authorization': 'Bearer ' + key}) as response:
            if response.status_code == 401:
                return '代理鉴权未通过'
            response.raise_for_status()
            raw = bytearray()
            async for chunk in response.aiter_raw():
                raw.extend(chunk)
                if len(raw) > 1024:
                    raise ValueError('oversized response')
    data = json.loads(raw)
    count = data.get('allowed')
    if data.get('ok') is not True or type(count) is not int or not 0 <= count <= 24:
        raise ValueError('invalid health')
    return f'隧道与代理可达，授权映射 {count} 项'


async def _bounded(probe):
    try:
        return await asyncio.wait_for(probe, 2.0)
    except Exception:
        # Never export probe exceptions, credentials, URLs or raw service responses.
        return None


def _presence(node: str, *, now: int) -> str:
    """Read only the explicitly mapped AB label, never individual sessions or plans."""
    if 'XIAOSHU_PRESENCE_VIEW' in os.environ:
        from . import presence_view
        try:
            return presence_view.read(node, now)
        except (ValueError, OSError, RuntimeError, KeyError):
            return 'AB 心跳源不可用'
    if _w3_configured():
        return 'AB 心跳源未配置或不可用'
    path = Path(os.getenv('XIAOSHU_PRESENCE_DB', ''))
    if not path.is_absolute() or not path.is_file():
        return 'AB 心跳源未配置或不可用'
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=0.4)) as db:
            stamp, = db.execute(
                'SELECT MAX(last_heartbeat_at) FROM agent_presence WHERE node COLLATE BINARY = ?',
                (node,),
            ).fetchone()
    except sqlite3.Error:
        return 'AB 心跳源不可用'
    if stamp is None or stamp == 0:
        return 'AB 无匹配心跳'
    if type(stamp) is not int or not 0 < stamp <= now:
        return 'AB 心跳时间异常'
    age = now - stamp
    if age > 60:
        return 'AB 心跳已过期'
    return f'AB 心跳有效（{age} 秒前）'


def _windows_resources(values: dict) -> list[str]:
    """Validate the same numeric allowlist at ingestion and when reading the private file."""
    if not isinstance(values, dict) or set(values) - {
            'cpu_pct', 'memory_mib', 'disk_mib', 'uptime_s', 'gpus'}:
        raise ValueError('unknown resource')

    def number(value, maximum):
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError('invalid counter')
        return value

    def capacity(pair):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('invalid capacity')
        total = number(pair[1], 2**40)
        free = number(pair[0], total)
        if not total:
            raise ValueError('empty capacity')
        return f'{free / 1024:.1f}/{total / 1024:.1f} GiB'

    parts = []
    if 'cpu_pct' in values:
        parts.append(f"CPU {number(values['cpu_pct'], 100)}%")
    for key, name in (('memory_mib', '内存'), ('disk_mib', '系统盘')):
        if key in values:
            parts.append(f'{name}可用 {capacity(values[key])}')
    if 'uptime_s' in values:
        minutes = number(values['uptime_s'], 2**32) // 60
        parts.append(f'运行 {minutes // 60} 小时 {minutes % 60} 分钟')
    cards = values.get('gpus', [])
    if not isinstance(cards, list) or len(cards) > 8:
        raise ValueError('invalid GPU list')
    seen = set()
    for card in cards:
        if not isinstance(card, list) or len(card) != 4:
            raise ValueError('invalid GPU record')
        index, busy = number(card[0], 255), number(card[1], 100)
        if index in seen:
            raise ValueError('duplicate GPU index')
        seen.add(index)
        parts.append(f'GPU {index} {busy}% · 显存可用 {capacity(card[2:])}')
    return parts


def _windows_snapshot(host: str, node: str, *, now: int) -> tuple[str, list[str]] | None:
    """Only the trusted local collector writes this file, never the web client."""
    path = os.getenv('XIAOSHU_WINDOWS_SNAPSHOT')
    if not path:
        return None
    try:
        data = json.loads(_private(Path(path)), object_pairs_hook=_unique_object)
        if (not host or not node or not isinstance(data, dict)
                or set(data) - {'resources_v1'} != {'host', 'node', 'sampled_at', 'state', 'ab_process'}
                or not isinstance(data['host'], str) or data['host'].lower() != host.lower()
                or data['node'] != node or type(data['sampled_at']) is not int
                or not 0 < data['sampled_at'] <= now):
            return '系统状态未知', ['系统快照未通过校验']
        age = now - data['sampled_at']
        if age > 60:
            return '系统状态未知', ['系统快照已过期']
        if data['state'] != 'verified' or type(data['ab_process']) is not bool:
            return '系统状态未知', ['本次系统核验未成功']
        process = '检测到 AB 进程' if data['ab_process'] else '未检测到 AB 进程'
        resources = _windows_resources(data.get('resources_v1', {}))
        return f'Windows 身份已核实（{age} 秒前）', [process, *resources]
    except (OSError, ValueError, RecursionError):
        return '系统状态未知', ['系统快照不可用']


def _windows_node(host: str, *, now_ns: int | None = None) -> tuple[str, list[str]]:
    """Linux receiver receipt; never infer W3 from session presence or the legacy snapshot."""
    unknown = '系统状态未知'
    invalid = (unknown, ['节点响应未通过校验'])
    try:
        path = Path(os.environ['XIAOSHU_WINDOWS_NODE'])
        binding = os.environ['XIAOSHU_WINDOWS_BINDING']
        if (not host or not re.fullmatch('[0-9a-f]{32}', binding)
                or path.name != 'windows-node.json' or not path.is_absolute() or path.resolve() != path):
            return invalid
        folder = path.parent.lstat()
        if folder.st_uid != os.geteuid() or stat.S_IMODE(folder.st_mode) != 0o700:
            return invalid
        data = json.loads(_private(path), object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or data.get('schema') != 'ab.windows.binding.v1':
            return invalid
        if data == {'schema': 'ab.windows.binding.v1', 'state': 'revoked'}:
            return unknown, ['节点配对已撤销']
        base = {'schema', 'host', 'binding', 'pin', 'state'}
        if (not isinstance(data.get('host'), str) or not data['host'].isascii()
                or data['host'].lower() != host.lower() or data.get('binding') != binding
                or not isinstance(data.get('pin'), str)
                or not re.fullmatch(r'SHA256:[A-Za-z0-9+/]{43}', data['pin'])):
            return invalid
        if set(data) == base and data['state'] in ('paired', 'unknown'):
            return unknown, ['已配对 · 待采样' if data['state'] == 'paired' else '节点响应未确认']
        if (set(data) != base | {'received_ns', 'boot_id', 'resources_v1'} or data['state'] != 'fresh'
                or type(data['received_ns']) is not int or data['received_ns'] <= 0
                or data['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip()):
            return invalid
        if now_ns is None:
            now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        elapsed = now_ns - data['received_ns']
        if elapsed < 0:
            return invalid
        if elapsed > 60_000_000_000:
            return unknown, ['节点响应已过期']
        resources = _windows_resources(data['resources_v1'])
        return f'Windows 节点已响应（{elapsed // 1_000_000_000} 秒前）', resources or ['资源未确认']
    except (KeyError, OSError, ValueError, RecursionError, RuntimeError):
        return unknown, ['节点记录不可用']


def _w3_configured():
    return 'XIAOSHU_WINDOWS_NODE' in os.environ or 'XIAOSHU_WINDOWS_BINDING' in os.environ


def check_windows_boundary():
    """Reject a visibly unsafe W3 reader before Web startup, including lifespan=off."""
    try:
        if 'XIAOSHU_PRESENCE_VIEW' in os.environ:
            from . import presence_view
            presence_view.mounted()
        elif _w3_configured() and 'XIAOSHU_PRESENCE_DB' in os.environ:
            raise ValueError
    except (OSError, KeyError, ValueError, RuntimeError):
        raise RuntimeError('presence_boundary_not_isolated') from None
    if not _w3_configured() and 'XIAOSHU_WINDOWS_PRIVATE_ROOT' not in os.environ:
        return
    try:
        import pwd
        path = Path(os.environ['XIAOSHU_WINDOWS_NODE'])
        private = Path(os.environ['XIAOSHU_WINDOWS_PRIVATE_ROOT'])
        binding = os.environ['XIAOSHU_WINDOWS_BINDING']
        uid = os.geteuid()
        folder = path.parent
        if (not re.fullmatch('[a-f0-9]{32}', binding) or uid == 0
                or not private.is_absolute() or private.resolve() != private
                or not path.is_absolute() or path.name != 'windows-node.json'
                or path.resolve(strict=True) != path or 'SSH_AUTH_SOCK' in os.environ
                or not os.statvfs(folder).f_flag & os.ST_RDONLY
                or not os.statvfs(path).f_flag & os.ST_RDONLY
                or set(folder.iterdir()) != {path}):
            raise ValueError
        for item, mode in ((folder, 0o700), (path, 0o600)):
            info = item.lstat()
            if info.st_uid != uid or stat.S_IMODE(info.st_mode) != mode:
                raise ValueError
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError
        # A missing home or an inaccessible SSH directory is expected in the reader.
        for hidden in (private, Path.home() / '.ssh', Path(pwd.getpwuid(uid).pw_dir) / '.ssh'):
            try:
                hidden.lstat()
            except (FileNotFoundError, PermissionError):
                continue
            raise ValueError
    except (OSError, KeyError, ValueError, RuntimeError):
        raise RuntimeError('windows_boundary_not_isolated') from None
    if os.environ.get('XIAOSHU_ROUTER_SSH'):
        from .internet_router import isolated_options
        import subprocess
        try:
            isolated_options()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            raise RuntimeError('router_boundary_not_isolated') from None


async def _observe(profile, runtime, node=None, host='', *, paired=False, cpu_only=False):
    if profile == 'local':
        resources, ab, model = await asyncio.gather(
            _bounded(asyncio.to_thread(_resources)), _bounded(runtime.ab.get_status()),
            _bounded(runtime.router.check_fast_llm_health()))
        services = ['AB 可达' if ab and ab.reachable is True else 'AB 未确认',
                    '模型接口可达' if model is True else '模型未确认']
        return '本机系统 / 健康接口', '在线 · 小舒运行中', services + (resources or ['资源未确认'])
    if profile == 'automation':
        status = await _bounded(_proxy_status())
        return '回环代理健康检查', '主机状态未知', [status or '隧道或代理未确认', 'HA 服务未单独核验']
    if profile == 'windows':
        if paired:
            signal = 'AB 会话未绑定'
            if node and not cpu_only:
                value = await _bounded(asyncio.to_thread(_presence, node, now=int(time.time())))
                signal = (value or 'AB 心跳未确认').replace('AB ', 'AB 会话', 1)
            item = await _bounded(asyncio.to_thread(_windows_node, host))
            status, samples = item or ('系统状态未知', ['节点记录不可用'])
            return 'Windows 节点 / AB 会话', status, [signal, *samples]
        if node:
            now = int(time.time())
            snapshot = _bounded(asyncio.to_thread(_windows_snapshot, host, node, now=now))
            if cpu_only:
                observation, details = await snapshot, []
            else:
                signal, observation = await asyncio.gather(_bounded(asyncio.to_thread(_presence, node, now=now)), snapshot)
                details = [signal or 'AB 心跳未确认']
            if not observation:
                return 'AB 节点记录', '系统状态未知', details
            status, samples = observation
            return 'AB 会话记录 / 系统核验', status, [*details, *samples]
        return '家庭登记', '状态未知', ['未接入受信心跳']
    return '家庭预登记', '已登记 · 待配对', ['未接入，不探测']


async def recheck_windows(rows):
    """Re-project after waiting for other devices so a revoked receipt cannot survive."""
    if not _w3_configured():
        return
    row = next((entry for entry in rows if entry['key'] == 'node:windows'), None)
    if not row:
        return

    def recheck():
        host, routes, management, _ = _registry(Path(os.environ['XIAOSHU_NODE_REGISTRY']))['windows']
        if (not host or row['name'] != _PROFILES['windows'][0] + ' · ' + host
                or routes != row['addresses'] or management != row['management_ip']):
            return None
        return _windows_node(host)

    result = await _bounded(asyncio.to_thread(recheck))
    status, samples = result or ('系统状态未知', ['节点记录不可用'])
    row.update(status=status, capabilities=row['capabilities'][:1] + samples)


async def snapshot(runtime, *, allow_presence=False, profiles_only=None, cpu_only=False):
    path = os.getenv('XIAOSHU_NODE_REGISTRY')
    if not path:
        return [], '未配置'
    try:
        profiles = await asyncio.to_thread(_registry, Path(path))
    except (OSError, ValueError, RecursionError):
        return [], '档案不可用'

    async def row(profile, host, addresses, management, node):
        name, aliases = _PROFILES[profile]
        if host:
            name += ' · ' + host
        binding = node if allow_presence else None
        paired = profile == 'windows' and allow_presence and _w3_configured()
        source, status, details = await _observe(profile, runtime, binding, host, paired=paired, cpu_only=cpu_only)
        live = profile in ('local', 'automation') or bool(binding) or paired
        return dict(key='node:' + profile, kind='satellite' if profile == 'iphone6s' else 'node',
                    name=name, aliases=aliases, addresses=addresses, management_ip=management,
                    rooms=[], source=source,
                    status=status, capabilities=details, access='L0 只读' if live else '仅登记',
                    count=1, checked_at=int(time.time()) if live else None)

    entries = await asyncio.gather(*(row(k, *v) for k, v in profiles.items()
                                     if profiles_only is None or k in profiles_only))
    return entries, f'{len(entries)} 份档案'
