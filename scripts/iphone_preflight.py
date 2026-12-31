"""Read fixed Linux listener, bind policy and public certificate metadata. Never bind or connect."""
import argparse
import json
from pathlib import Path
import re
import ssl
import subprocess

from . import iphone_entry_check as entry


CANDIDATES = (443, 853, 9443, 9444)
PRODUCTION = 8443
CAP_NET_BIND_SERVICE = 10


def bind_policy():
    floor = int(Path('/proc/sys/net/ipv4/ip_unprivileged_port_start').read_text())
    status = Path('/proc/self/status').read_text()
    mask, = re.findall(r'^CapEff:[ \t]+([0-9a-fA-F]{1,16})$', status, re.MULTILINE)
    if not 0 <= floor <= 65535:
        raise ValueError('unexpected port floor')
    return floor, bool(int(mask, 16) & (1 << CAP_NET_BIND_SERVICE))


def snapshot():
    ports = (*CANDIDATES, PRODUCTION)
    rows = subprocess.check_output(
        ['/usr/bin/ss', '-Hltn', ' or '.join(f'sport = :{p}' for p in ports)],
        text=True, timeout=5, stderr=subprocess.DEVNULL,
    )
    # Keep endpoints only for drift detection. Include the pinned listener as a positive control.
    endpoints = []
    for row in rows.splitlines():
        state, _, _, local, _ = row.split()
        address, _, number = local.rpartition(':')
        port = int(number)
        if state != 'LISTEN' or not address or port not in ports:
            raise ValueError('unexpected listener metadata')
        endpoints.append((port, address))
    if [addr for port, addr in endpoints if port == PRODUCTION] != ['0.0.0.0']:
        raise ValueError('production listener not confirmed')
    return sorted(endpoints), bind_policy(), entry.public_pem()


def _bound_resolver():
    # ss -B includes bound, inactive TCP sockets omitted by -l. Never attempt a bind.
    result = subprocess.run(['/usr/bin/ss', '-HntB', 'sport = :9444'],
                            capture_output=True, text=True, timeout=5, check=True)
    if result.stderr:
        raise ValueError('incomplete socket view')
    endpoints = []
    for row in result.stdout.splitlines():
        recv, send, local, peer = row.split()
        address, _, port = local.rpartition(':')
        if (not recv.isdecimal() or not send.isdecimal() or not address or port != '9444'
                or not peer.endswith(':*')):
            raise ValueError('unexpected bound socket metadata')
        endpoints.append(address)
    return sorted(endpoints)


def inspect(*, resolver_port=False):
    before = snapshot()
    bound = _bound_resolver() if resolver_port else None
    production = entry.inspect(False)  # Pinned unit, process and namespace; no TLS handshake.
    if before != snapshot() or (resolver_port and bound != _bound_resolver()):
        raise ValueError('local metadata changed')
    endpoints, (floor, effective), pem = before
    observed = {p for p, _ in endpoints}
    tcp = {p: 'observed' if p in observed else 'not_observed' for p in CANDIDATES}
    if production['local_443'] != ('unverified_listener' if 443 in observed else 'not_observed'):
        raise ValueError('inconsistent HTTPS observations')
    report = {
        'decision': 'HOLD', 'scope': 'current_netns_and_process', 'tcp': tcp,
        'unprivileged_port_start': floor, 'below_floor': [p for p in CANDIDATES if p < floor],
        'effective_bind_service': effective, 'production_8443': 'pinned_listener',
        'production_cert_file': entry.public_profile(ssl.PEM_cert_to_DER_cert(pem)),
        'production_cert_reuse': 'excluded',
    }
    if resolver_port:
        report['resolver_9444'] = {
            'tcp_bound_inactive': 'observed' if bound else 'not_observed',
            'ingress_policy': 'unknown',
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--resolver-port', action='store_true', help='also check inactive TCP binds on 9444')
    args = parser.parse_args(argv)
    try:
        report = inspect(resolver_port=args.resolver_port)
    except Exception:  # Do not disclose host, systemd or certificate details on failure.
        print(json.dumps({'decision': 'HOLD', 'error': 'preflight_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
