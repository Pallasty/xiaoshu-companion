"""Check the pinned Xiaoshu entry only. Never deploy or infer a separate trial site."""
import argparse
import json
import socket
import ssl
import subprocess

from .release_admission import BASE, RUNTIME, service

CERT = RUNTIME / 'certs/lan.crt'
LAN_IDENTITY = '192.168.1.9'  # README identity for certificate validation, not a network target.


def listeners(pid):
    rows = subprocess.check_output(
        ['/usr/bin/ss', '-Hltpn', 'sport = :8443 or sport = :443'], text=True,
        timeout=5, stderr=subprocess.DEVNULL,
    )
    bound = [line.split(maxsplit=5) for line in rows.splitlines() if line.strip()]
    if any(len(row) < 5 for row in bound):
        raise ValueError('unexpected socket metadata')
    app = [row for row in bound if row[3].endswith(':8443')]
    if (len(app) != 1 or app[0][3] != '0.0.0.0:8443' or len(app[0]) != 6
            or f'pid={pid},' not in app[0][5]):
        raise ValueError('listener not tied to the pinned application')
    # Port 443 is not contacted. Even a listener here proves no hosting permission.
    return any(row[3].endswith(':443') for row in bound)


def verify_leaf():
    if CERT.is_symlink() or not CERT.is_file():
        raise ValueError('expected the installed public certificate')
    pem = CERT.read_text(encoding='ascii')
    expected = ssl.PEM_cert_to_DER_cert(pem)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.hostname_checks_common_name = False
    context.load_verify_locations(cadata=pem)
    with socket.create_connection(('127.0.0.1', 8443), timeout=3) as local:
        with context.wrap_socket(local, server_hostname=LAN_IDENTITY) as peer:
            if peer.getpeercert(binary_form=True) != expected:
                raise ValueError('different certificate')


def inspect(tls_loopback):
    before, proc = service()
    if not (proc / 'ns/net').samefile('/proc/self/ns/net'):
        raise ValueError('different network namespace')
    other = listeners(before['MainPID'])
    if tls_loopback:
        verify_leaf()
    if listeners(before['MainPID']) != other or service()[0] != before:
        raise ValueError('entry changed during inspection')
    return {
        'decision': 'HOLD', 'baseline': BASE, 'production_8443': 'direct_ipv4_listener',
        'local_443': 'unverified_listener' if other else 'not_observed',
        'tls': 'pinned_leaf_and_lan_san_verified' if tls_loopback else 'not_checked',
        'unverified': ['iphone_trust', 'independent_origin', 'lan_access', 'expiry_and_withdrawal'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--tls-loopback', action='store_true', help='one local TLS handshake; no HTTP')
    args = parser.parse_args()
    try:
        report = inspect(args.tls_loopback)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError):
        print(json.dumps({'decision': 'HOLD', 'error': 'entry_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
