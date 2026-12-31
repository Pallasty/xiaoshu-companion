"""Compare local DHCPv4 DNS provenance with resolved. No DNS queries or gateway access."""
import argparse
import ipaddress
import json
import socket
import subprocess

from .iphone_entry_check import LAN_IDENTITY


_PRIVATE = tuple(map(ipaddress.IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))


def _read(*args):
    return subprocess.check_output(
        list(args), text=True, timeout=5, stderr=subprocess.DEVNULL,
        env={'LC_ALL': 'C', 'PATH': '/usr/sbin:/usr/bin'},
    )


def _address(octets):
    if not (isinstance(octets, list) and len(octets) == 4
            and all(type(n) is int and 0 <= n <= 255 for n in octets)):
        raise ValueError('invalid IPv4 metadata')
    return ipaddress.IPv4Address(bytes(octets))


def snapshot():
    # Retain only the comparison fields in memory. Never log the raw networkd JSON.
    route, = json.loads(_read('/usr/sbin/ip', '-j', '-4', 'route', 'show', 'default'))
    if route['protocol'] != 'dhcp' or route['prefsrc'] != LAN_IDENTITY:
        raise ValueError('expected the pinned LAN default')
    gateway = ipaddress.IPv4Address(route['gateway'])
    name = route['dev']
    index = socket.if_nametoindex(name)
    link = json.loads(_read('/usr/bin/networkctl', '--json=short', '--no-pager', '--lines=0',
                            'status', str(index)))
    if (link['Name'] != name or link['Index'] != index or link['Type'] != 'ether'
            or link['AdministrativeState'] != 'configured' or link['OperationalState'] != 'routable'):
        raise ValueError('unconfirmed link')

    targets = []
    for row in link['DNS']:
        if (row['Family'] != socket.AF_INET or row['ConfigSource'] != 'DHCPv4'
                or _address(row['ConfigProvider']) != gateway):
            raise ValueError('unconfirmed DHCP source')
        targets.append(_address(row['Address']))
    label, _, values = _read('/usr/bin/resolvectl', 'dns', str(index)).partition(': ')
    if (label != f'Link {index} ({name})' or not targets or len(set(targets)) != len(targets)
            or values.split() != list(map(str, targets))):
        raise ValueError('resolver list not verified')
    return name, index, gateway, tuple(targets)


def _category(address, gateway):
    if address == gateway:
        return 'gateway'
    if any(address in network for network in _PRIVATE):
        return 'other_private'
    if address.is_global and not address.is_multicast:
        return 'public_candidate'
    raise ValueError('special address')


def inspect():
    first = snapshot()
    if first != snapshot():
        raise ValueError('link changed')
    _, _, gateway, targets = first
    kinds = {_category(address, gateway) for address in targets}
    return {
        'decision': 'HOLD', 'scope': 'linux_link_only', 'dhcp_provider': 'gateway',
        'dns_count': len(targets), 'resolved_match': True,
        'dns_targets': kinds.pop() + '_only' if len(kinds) == 1 else 'mixed',
    }


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args(argv)
    try:
        report = inspect()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        print(json.dumps({'decision': 'HOLD', 'error': 'dhcp_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
