"""Classify Linux route choices locally. No probe packets or authorization decisions."""
import argparse
import ipaddress
import json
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


def inspect():
    first = snapshot()
    if first != snapshot():
        raise ValueError('route changed')
    lan, addresses, default, v4, v6 = first
    ips = [ipaddress.ip_address(addr) for addr in addresses]
    return {
        'decision': 'HOLD', 'wan_exclusive': 'unknown',
        'main_v4_lan': default[0] == lan if default else None,
        'lan_global_v6': any(ip.version == 6 and ip.is_global for ip in ips),
        'ipv4': _path(v4, lan), 'ipv6': _path(v6, lan),
    }


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args(argv)
    try:
        report = inspect()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        print(json.dumps({'decision': 'HOLD', 'error': 'route_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
