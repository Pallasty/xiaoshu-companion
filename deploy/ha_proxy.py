"""Host-side L0 gateway. Standard library only. Never forward client HTTP headers."""
import getpass
import http.client
import json
import os
import re
import secrets
import stat
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path.home() / '.config' / 'xiaoshu-ha'
ENTITY = re.compile(r'(light|fan|sensor)\.[a-z0-9_]{1,96}')
KINDS = {'light': ('light',), 'fan': ('fan',), 'sensor': ('temperature', 'humidity')}


def private_file(folder, name):
    fd = os.open(folder / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_size > 8192):
            raise ValueError('private file required')
        return f.read(8193).decode('ascii').strip()


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError('duplicate key')
    return dict(items)


def policy(folder):
    data = json.loads(private_file(folder, 'allow.json'), object_pairs_hook=unique)
    if not isinstance(data, dict) or len(data) > 24:
        raise ValueError('invalid mapping')
    for eid, kind in data.items():
        match = ENTITY.fullmatch(eid)
        if not match or kind not in KINDS[match[1]]:
            raise ValueError('invalid mapping')
    return data


def project(data, eid, kind):
    if not isinstance(data, dict) or data.get('entity_id') != eid:
        raise ValueError('entity mismatch')
    state = data.get('state')
    result = {'entity_id': eid, 'state': state}
    if state in ('unknown', 'unavailable'):
        return result
    if kind in ('light', 'fan'):
        if state not in ('on', 'off'):
            raise ValueError('invalid switch state')
        return result
    attrs = data.get('attributes')
    if (not isinstance(attrs, dict) or attrs.get('device_class') != kind
            or not isinstance(state, str) or not re.fullmatch(r'-?[0-9]{1,3}(?:\.[0-9]{1,6})?', state)):
        raise ValueError('invalid sensor')
    unit = attrs.get('unit_of_measurement')
    if not ((kind == 'temperature' and unit in ('°C', '°F') and -150 <= float(state) <= 400)
            or (kind == 'humidity' and unit == '%' and 0 <= float(state) <= 100)):
        raise ValueError('invalid reading')
    result['attributes'] = {'device_class': kind, 'unit_of_measurement': unit}
    return result


def read_one(port, token, eid, kind):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        conn.request('GET', '/api/states/' + eid, headers={'Authorization': 'Bearer ' + token})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError('upstream rejected')
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError('response too large')
        return project(json.loads(raw, object_pairs_hook=unique), eid, kind)
    finally:
        conn.close()


def handler(folder, port=8123):
    class Gateway(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass  # No request log (including entity IDs, tokens and error bodies).

        def reply(self, code, data=None):
            body = json.dumps(data if data is not None else {'ok': False}).encode()
            self.send_response(code)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def deny(self):
            self.reply(405)

        do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = deny

        def do_GET(self):
            try:
                client = private_file(folder, 'client.key')
                auth = self.headers.get_all('Authorization', [])
                if (not re.fullmatch('[a-f0-9]{64}', client) or len(auth) != 1
                        or not secrets.compare_digest(auth[0].encode(), ('Bearer ' + client).encode())):
                    return self.reply(401)
            except (OSError, ValueError):
                return self.reply(503)
            try:
                allowed = policy(folder)
            except (OSError, ValueError, RecursionError):
                return self.reply(403)
            if self.path == '/healthz':
                return self.reply(200, {'ok': True, 'allowed': len(allowed)})
            eid = self.path.removeprefix('/api/states/')
            if eid == self.path or eid not in allowed:
                return self.reply(403)
            try:
                token = private_file(folder, 'ha.token')
                if not re.fullmatch('[!-~]{1,4096}', token):
                    return self.reply(503)
            except (OSError, ValueError):
                return self.reply(503)
            try:
                data = read_one(port, token, eid, allowed[eid])
                if (policy(folder).get(eid) != allowed[eid] or client != private_file(folder, 'client.key')
                        or token != private_file(folder, 'ha.token')):
                    return self.reply(403)
            except (OSError, ValueError, http.client.HTTPException, RecursionError):
                return self.reply(502)
            return self.reply(200, data)
    return Gateway


def save_token():
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise SystemExit('Interactive terminal required')
    import warnings
    warnings.simplefilter('error', getpass.GetPassWarning)
    token = getpass.getpass('HA token (hidden): ')
    if not re.fullmatch('[!-~]{16,4096}', token):
        raise SystemExit('Invalid token format')
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as out:
        out.write(token.encode('ascii'))
    os.replace(out.name, ROOT / 'ha.token')
    print('Saved on HA host. Allowlist unchanged.')


if __name__ == '__main__':
    if sys.argv[1:] == ['set-token']:
        save_token()
    elif sys.argv[1:] == ['serve']:
        ThreadingHTTPServer(('127.0.0.1', 18123), handler(ROOT)).serve_forever()
    else:
        raise SystemExit('Expected serve or set-token')
