"""Classify Linux route choices locally. No probe packets or authorization decisions."""
import argparse
import ipaddress
import json
from pathlib import Path
import re
import subprocess

from .iphone_entry_check import LAN_IDENTITY


def _ip(*args):
    rows = json.loads(subprocess.check_output(
        ['/usr/sbin/ip', '-j', *args], timeout=4, stderr=subprocess.DEVNULL))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError('unexpected routing metadata')
    return rows


def snapshot():
    # Keep only the relevant metadata in memory, never serialize this snapshot.
    lan, = [row for row in _ip('addr') if any(
        entry['local'] == LAN_IDENTITY for entry in row['addr_info'])]
    addresses = sorted(entry['local'] for entry in lan['addr_info'])
    # route get asks the kernel, not the destination. One lookup is not a catch-all.
    v4 = _ip('-4', 'route', 'get', '1.1.1.1')
    v6 = _ip('-6', 'route', 'get', '2606:4700:4700::1111')
    defaults = _ip('-4', 'route', 'show', 'default')
    kinds = {row['ifname']: row.get('linkinfo', {}).get('info_kind')
             for row in _ip('-d', 'link')}

    def selected(rows):
        if len(rows) != 1:
            return None
        row = rows[0]
        dev = row['dev']
        return dev, kinds[dev], row.get('prefsrc'), row.get('gateway'), row.get('table')

    return lan['ifname'], addresses, selected(defaults), selected(v4), selected(v6)


def _path(route, lan):
    if not route or not route[2]:
        return 'unknown'
    device, kind, source, _, _ = route
    if kind in ('ovpn', 'tun', 'wireguard', 'ipip', 'gre', 'ip6tnl'):
        return 'tunnel'
    if ipaddress.ip_address(source).is_link_local:
        return 'link_local_source'
    return 'lan_interface' if device == lan else 'other_interface'


def _kernel_flags(lan):
    # Only the pinned IPv4 link is eligible, never a caller-supplied path.
    if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,14}', lan) or lan in ('all', 'default'):
        raise ValueError('unverifiable LAN interface')

    def flag(relative, allowed):
        value = (Path('/proc/sys/net') / relative).read_text().strip()
        if value not in allowed:
            raise ValueError('unexpected kernel flag')
        return int(value)

    return (flag('ipv4/ip_forward', ('0', '1')),
            flag('ipv6/conf/all/forwarding', ('0', '1')),
            flag('ipv4/conf/all/rp_filter', ('0', '1', '2')),
            flag(f'ipv4/conf/{lan}/rp_filter', ('0', '1', '2')))


def inspect(*, ingress=False):
    def sample():
        route = snapshot()
        return route, _kernel_flags(route[0]) if ingress else None

    first, flags = sample()
    if (first, flags) != sample():
        raise ValueError('route or policy changed')
    lan, addresses, default, v4, v6 = first
    ips = [ipaddress.ip_address(addr) for addr in addresses]
    report = {
        'decision': 'HOLD', 'wan_exclusive': 'unknown',
        'main_v4_lan': default[0] == lan if default else None,
        'lan_global_v6': any(ip.version == 6 and ip.is_global for ip in ips),
        'ipv4': _path(v4, lan), 'ipv6': _path(v6, lan),
    }
    if flags is not None:
        v4_forward, v6_forward, global_mode, link_mode = flags
        # Linux uses max(all, interface). Even strict reverse paths are not a source ACL.
        report['ingress'] = {
            'ipv4_forwarding': bool(v4_forward), 'ipv6_all_forwarding': bool(v6_forward),
            'lan_ipv4_rp_filter': ('off', 'strict', 'loose')[max(global_mode, link_mode)],
            'source_isolation': 'unknown',
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ingress', action='store_true', help='include local forwarding and reverse path flags')
    args = parser.parse_args(argv)
    try:
        report = inspect(ingress=args.ingress)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        print(json.dumps({'decision': 'HOLD', 'error': 'route_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
