"""Opt-in public DNS snapshot, not a DNS editor, ACME client or LAN authorization."""
import argparse
import http.client
import json
import re
from urllib.parse import urlencode


LABEL = re.compile(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?')
CHALLENGE = '_acme-challenge.'


def query(name, kind):
    # Fixed resolver, no credentials, redirects, proxy environment or record mutations.
    params = urlencode({'name': name, 'type': kind, 'do': 'true'})
    conn = http.client.HTTPSConnection('cloudflare-dns.com', timeout=5)
    try:
        conn.request('GET', '/dns-query?' + params, headers={'Accept': 'application/dns-json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError('DNS unavailable')
        data = response.read(65537)
        if len(data) > 65536:
            raise ValueError('DNS response too large')
        return json.loads(data)
    finally:
        conn.close()


def classify(name, kind, reply):
    """Treat negative results without an enclosing SOA as inconclusive."""
    try:
        question, = reply['Question']
        status = reply['Status']
        if (question['name'].lower().removesuffix('.') != name or question['type'] != kind
                or reply['TC'] is not False or type(status) is not int or status not in (0, 3)):
            return 'unknown'
        answers = reply.get('Answer', [])
        if not isinstance(answers, list):
            return 'unknown'
        if answers:
            if status != 0:
                return 'unknown'
            types = {row['type'] for row in answers
                     if row['name'].lower().removesuffix('.') == name}
            if 5 in types:
                return 'alias'
            return 'present' if kind in types else 'unknown'
        for row in reply.get('Authority', []):
            zone = row['name'].lower().removesuffix('.')
            if row['type'] == 6 and zone and (name == zone or name.endswith('.' + zone)):
                return 'nxdomain' if status == 3 else 'nodata'
    except (KeyError, ValueError, AttributeError, TypeError):
        pass
    return 'unknown'


def inspect(host, lookup):
    labels = host.split('.')
    if (len(labels) != 3 or labels[-1] != 'uk'
            or not all(LABEL.fullmatch(label) for label in labels)):
        raise ValueError('expected a public DNS hostname')
    results = {}

    def check(key, name, kind):
        try:
            results[key] = classify(name, kind, lookup(name, kind))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            results[key] = 'unknown'

    for rr, kind in [('A', 1), ('AAAA', 28), ('HTTPS', 65)]:
        check('host.' + rr, host, kind)
    for rr, kind in [('TXT', 16), ('NS', 2), ('CNAME', 5)]:
        check('challenge.' + rr, CHALLENGE + host, kind)
    # Report each level separately; do not infer issuer permission from record presence.
    for depth in range(len(labels)):
        check(f'caa.{depth}', '.'.join(labels[depth:]), 257)
    return {'decision': 'HOLD', 'public': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--public-name', help='Disclose one approved host.zone.uk name to Cloudflare DNS over HTTPS')
    args = parser.parse_args(argv)
    if args.public_name is None:
        print(json.dumps({'decision': 'HOLD', 'public': 'not_checked'}))
        return 2
    try:
        report = inspect(args.public_name.lower().removesuffix('.'), query)
    except ValueError:
        print(json.dumps({'decision': 'HOLD', 'error': 'invalid_name'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 1 if 'unknown' in report['public'].values() else 2


if __name__ == '__main__':
    raise SystemExit(main())
