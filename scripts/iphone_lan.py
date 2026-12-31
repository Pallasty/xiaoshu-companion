"""B20 isolated HTTPS trial. No real LAN binding, production imports or HTTP admin API."""
import asyncio
import hashlib
import math
import socket
import ssl

from scripts import iphone_identity
from scripts.build_iphone_trial import build

HOST = 'iphone-trial.invalid'
# Two distinct loopback sources model the approved terminal and a network change.
HOME_PEER = '127.0.0.2'
REVIEWED = '46a4afd1cafddb31c10f4d330ee774991ec75421738852a9ab5e220334d0a1cb'


def server_context(trust_pem):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cadata=trust_pem)
    context.num_tickets = 0
    context.sni_callback = lambda _, name, __: None if name == HOST else ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
    return context


def direct_request(raw, port):
    """One HTTP/1.1 navigation; no request bodies, URL arguments or proxy identity."""
    line, *fields = raw[:-4].split(b'\r\n')
    if line != b'GET / HTTP/1.1':
        return False
    headers = {}
    for field in fields:
        name, sep, value = field.partition(b':')
        name = name.lower()
        if not sep or not name.replace(b'-', b'').isalnum() or name in headers:
            return False
        if name.startswith(b'x-forwarded-') or name in {
            b'cookie', b'authorization', b'forwarded', b'x-real-ip', b'transfer-encoding',
            b'content-length', b'expect', b'upgrade', b'origin', b'proxy-authorization',
        }:
            return False
        headers[name] = value.strip()
    return (headers.get(b'host') == f'{HOST}:{port}'.encode()
            and headers.get(b'sec-fetch-site', b'none') in (b'none', b'same-origin'))


def response(body):
    status = b'200 OK' if body else b'403 Forbidden'
    return (b'HTTP/1.1 ' + status + b'\r\nConnection: close\r\n'
            b'Cache-Control: private, no-store, no-transform\r\nReferrer-Policy: no-referrer\r\n'
            b"Content-Security-Policy: frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\n"
            b'X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\n'
            b'Content-Type: text/html; charset=utf-8\r\nContent-Length: '
            + str(len(body)).encode() + b'\r\n\r\n' + body)


def bounded_deadline(seconds, cutoff):
    """A shared monotonic cutoff can shorten, never extend, the local limit."""
    now = asyncio.get_running_loop().time()
    if cutoff is None:
        return now + seconds
    if type(cutoff) is not float or not math.isfinite(cutoff) or cutoff <= now:
        raise ValueError('Invalid monotonic cutoff')
    return min(now + seconds, cutoff)


class Trial:
    """A single event loop owns the approval, deadline and all TLS connections."""
    def __init__(self, *, identity_state=None):
        self._identity_state = identity_state
        page = build().encode('utf-8')
        if hashlib.sha256(page).hexdigest() != REVIEWED:
            raise ValueError('Unreviewed trial content')
        self._page = response(page)
        self._listener = self._owner = self._timer = None
        self._started = False
        self._closed = False
        self._writers = set()

    async def start(self, context):
        if self._closed or self._started or socket.if_nameindex() != [(1, 'lo')]:
            raise RuntimeError('Only a fresh, loopback-only trial is allowed')
        if not isinstance(context, ssl.SSLContext) or context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError('Client authentication required')
        # Reserve before yielding; even a failed start consumes this instance.
        self._started = True
        self._listener = await asyncio.start_server(
            self._serve, '127.0.0.1', 0, family=socket.AF_INET, ssl=context,
            ssl_handshake_timeout=3, ssl_shutdown_timeout=1, limit=8192,
        )
        if self._closed:
            self._listener.close()
            raise RuntimeError('Revoked during startup')
        return self._listener.sockets[0].getsockname()[1]

    def approve(self, owner_pin, seconds, *, cutoff=None):
        """Local operator pins one previously verified client leaf. Never learn it from HTTP."""
        if self._closed or not self._listener or self._owner is not None:
            raise RuntimeError('Not awaiting approval')
        if type(seconds) is not int or not 1 <= seconds <= 3600:
            raise ValueError('Invalid trial window')
        if not isinstance(owner_pin, bytes) or len(owner_pin) != 32:
            raise ValueError('Expected a SHA256 client certificate fingerprint')
        deadline = bounded_deadline(seconds, cutoff)
        self._timer = asyncio.get_running_loop().call_at(deadline, self.revoke)
        self._owner = owner_pin

    def revoke(self):
        self._closed = True
        self._owner = None
        if self._timer:
            self._timer.cancel()
        if self._listener:
            self._listener.close()
        for writer in self._writers:
            writer.close()

    def _allowed(self, writer):
        if self._owner is None or asyncio.get_running_loop().time() >= self._timer.when():
            return False
        if writer.get_extra_info('peername')[0] != HOME_PEER:
            return False
        if self._identity_state is not None:
            record = iphone_identity.current(self._identity_state)
            if record is None or record[1] != self._owner:
                return False
        cert = writer.get_extra_info('ssl_object').getpeercert(binary_form=True)
        return bool(cert) and hashlib.sha256(cert).digest() == self._owner

    async def _serve(self, reader, writer):
        self._writers.add(writer)
        try:
            if self._closed:
                return
            async with asyncio.timeout(3):
                eligible = self._allowed(writer)
                raw = await reader.readuntil(b'\r\n\r\n')
                port = writer.get_extra_info('sockname')[1]
                # No await between final recheck and handing off the bytes.
                ok = eligible and direct_request(raw, port) and self._allowed(writer)
                writer.write(self._page if ok else response(b''))
                await writer.drain()
        except (TimeoutError, OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass  # No request or credential logging.
        finally:
            self._writers.discard(writer)
            writer.close()
