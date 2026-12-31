"""Owner-only, read-only nft evidence for inbound TCP 9444. Never grant admission."""
import hashlib
import json
import os
import re
import resource
import subprocess
import sys


FAMILIES = {'ip': ('v4',), 'ip6': ('v6',), 'inet': ('v4', 'v6'),
            'bridge': ('v4', 'v6'), 'netdev': ('v4', 'v6')}
HOOKS = ('ingress', 'prerouting', 'input', 'forward')


class MetadataUnavailable(Exception):
    pass


class ChainUnavailable(Exception):
    pass


def _read(*key):
    # nft parses even separate argv words as a command. Only admit simple identifiers.
    if key and (len(key) != 3 or key[0] not in FAMILIES or not all(
            re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,254}', n) for n in key[1:])):
        raise ValueError('unsupported identifier')
    target = ['chain', *key] if key else ['chains']
    result = subprocess.run(
        ['/usr/bin/sudo', '-n', '--', '/usr/sbin/nft', '-j', '-n', '-s', '-t', 'list', *target],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=8,
        env={'PATH': '/usr/sbin:/usr/bin', 'LC_ALL': 'C'}, cwd='/')
    if result.returncode or result.stderr:
        raise ChainUnavailable if key else MetadataUnavailable
    rows = json.loads(result.stdout)['nftables']
    if not isinstance(rows, list) or not rows or rows[0]['metainfo']['json_schema_version'] != 1:
        raise ValueError('unsupported schema')
    return rows[1:]


def _port(value):
    if type(value) is int:
        return value == 9444
    if isinstance(value, dict) and 'range' in value:
        lo, hi = value['range']
        if type(lo) is type(hi) is int and 0 <= lo <= hi <= 65535:
            return lo <= 9444 <= hi
    if isinstance(value, dict) and 'set' in value:
        matches = [_port(v) for v in value['set']]
        if matches and None not in matches:
            return any(matches)
    return None


def _match(expr, family, hook):
    """Return False only for a known mismatch; unresolved predicates stay visible."""
    left, right = expr['left'], expr['right']
    if not isinstance(left, dict):
        return 'unknown'
    payload = left.get('payload', {})
    proto, field = payload.get('protocol'), payload.get('field')
    meta = left.get('meta', {}).get('key')
    if meta in ('iif', 'iifname', 'iifgroup'):
        return 'iface'
    if proto in ('ip', 'ip6') and family not in FAMILIES[proto]:
        return False
    if field == 'saddr':
        return 'source'
    if expr['op'] not in ('==', 'in'):
        return 'unknown'
    if hook in ('input', 'forward'):
        if proto == 'udp' or (meta == 'l4proto' and right in ('udp', 17)):
            return False
        if proto == 'tcp' and field == 'dport':
            match = _port(right)
            if match is not None:
                return 'port' if match else False
    return 'unknown'


def _candidates(expressions, family, hook):
    tags, branches = set(), []
    plain = all(set(e) <= {'accept', 'drop', 'reject', 'counter', 'log'} for e in expressions)
    for expression in expressions:
        (kind, value), = expression.items()
        if kind == 'match':
            tag = _match(value, family, hook)
            if tag is False:
                return set(), []
            tags.add(tag)
            right = value['right']
            if tag in ('iface', 'source') and (isinstance(right, (list, dict)) or
                                               str(right).startswith('@')):
                tags.add('unknown')
        elif kind in ('accept', 'drop', 'reject', 'return'):
            tags.add('unconditional_' + kind if plain else kind)
        elif kind in ('jump', 'goto'):
            tags.add('branch')
            branches.append(value['target'])
        elif kind in ('redirect', 'dnat', 'tproxy', 'mangle', 'masquerade', 'snat'):
            tags.add('rewrite')
        elif kind not in ('counter', 'log'):
            tags.add('unknown')
    return tags, branches


def snapshot():
    # Detect drift even when the visible categories are the same. No raw cache or disk file.
    digest = hashlib.sha256()
    result = {'v4': {}, 'v6': {}}
    pending = {}
    for row in _read():
        if 'table' in row:
            continue
        chain = row['chain']
        hook = chain.get('hook')
        if hook not in HOOKS or chain['family'] == 'arp':
            continue
        policy = chain['policy']
        if policy not in ('accept', 'drop'):
            raise ValueError('unsupported policy')
        key = chain['family'], chain['table'], chain['name']
        pending[key] = [(version, hook) for version in FAMILIES[key[0]]]
        for version, stage in pending[key]:
            result[version].setdefault(stage, set()).add('default_' + policy)
        digest.update(json.dumps(chain, sort_keys=True).encode())

    seen = set()
    while pending:
        key, paths = pending.popitem()
        if len(seen) >= 256:
            raise ValueError('review limit')
        seen.add(key)
        chain_seen = False
        for row in _read(*key):
            digest.update(json.dumps(row, sort_keys=True).encode())
            if 'table' in row:
                continue
            if 'chain' in row:
                c = row['chain']
                if (c['family'], c['table'], c['name']) != key:
                    raise ValueError('unexpected chain')
                chain_seen = True
                continue
            rule = row['rule']
            if (rule['family'], rule['table'], rule['chain']) != key:
                raise ValueError('unexpected rule')
            for version, hook in paths:
                tags, branches = _candidates(rule['expr'], version, hook)
                result[version][hook].update(tags)
                for target in branches:
                    child = (*key[:2], target)
                    if child in seen:
                        result[version][hook].add('unknown')
                    elif (version, hook) not in pending.setdefault(child, []):
                        pending[child].append((version, hook))
        if not chain_seen:
            raise ValueError('missing chain')
    summary = {v: {h: sorted(tags) for h, tags in hooks.items()} for v, hooks in result.items()}
    return summary, digest.digest()


def main(argv):
    report = {'decision': 'HOLD', 'tcp9444': 'unknown', 'source_isolation': 'unknown'}
    try:
        if argv != ['--owner-check'] or os.geteuid() == 0:
            raise ValueError('explicit non-root invocation required')
        first = snapshot()
        if first != snapshot():
            raise ValueError('drift')
        report['nft_candidates'] = first[0]
    except (Exception, KeyboardInterrupt) as error:
        # Never surface subprocess diagnostics, rule text, identifiers or a traceback.
        report['status'] = {MetadataUnavailable: 'metadata_unavailable',
                            ChainUnavailable: 'chain_unavailable'}.get(type(error), 'incomplete')
        print(json.dumps(report))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.exit(main(sys.argv[1:]))
