"""Real TLS, synthetic identity and network only. Run scripts/verify_iphone_lan.sh."""
import asyncio
from datetime import datetime, timedelta, timezone
import socket
import ssl
import tempfile
import unittest
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from scripts import iphone_lan as lan
from scripts.build_iphone_trial import build


def issue(name, purpose=None, issuer=None):
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject)
            .issuer_name(issuer[0].subject if issuer else subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(minutes=10))
            .add_extension(x509.BasicConstraints(ca=not issuer, path_length=None), critical=True))
    if purpose:
        cert = cert.add_extension(x509.ExtendedKeyUsage([purpose]), critical=False)
    if purpose == ExtendedKeyUsageOID.SERVER_AUTH:
        cert = cert.add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
    return cert.sign(issuer[1] if issuer else key, hashes.SHA256()), key


def load_pair(context, pair):
    # tmpfs only. The file is gone before the first socket opens.
    with tempfile.NamedTemporaryFile(dir='/tmp') as f:
        f.write(pair[0].public_bytes(serialization.Encoding.PEM))
        f.write(pair[1].private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
        f.flush()
        context.load_cert_chain(f.name)


class GuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_refuse_non_sandbox_before_bind(self):
        with patch('socket.if_nameindex', return_value=[(1, 'lo'), (2, 'eth0')]), \
                patch('asyncio.start_server') as start:
            with self.assertRaises(RuntimeError):
                await lan.Trial().start(None)
            start.assert_not_called()

    def test_changed_page_rejected(self):
        with patch.object(lan, 'build', return_value='not B14'), self.assertRaises(ValueError):
            lan.Trial()


@unittest.skipUnless(socket.if_nameindex() == [(1, 'lo')], 'requires private loopback namespace')
class HttpsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = issue('Ephemeral B20')
        trust = root[0].public_bytes(serialization.Encoding.PEM).decode()
        self.owner = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, root)
        self.other = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, root)  # same name, different key
        self.trust = trust
        self.pin = self.owner[0].fingerprint(hashes.SHA256())
        ctx = lan.server_context(trust)
        load_pair(ctx, issue(lan.HOST, ExtendedKeyUsageOID.SERVER_AUTH, root))
        self.service = lan.Trial()
        self.ctx = ctx
        self.port = await self.service.start(ctx)
        self.addCleanup(self.service.revoke)
        self.request = f'GET / HTTP/1.1\r\nHost: {lan.HOST}:{self.port}\r\n\r\n'.encode()

    async def connect(self, pair, source='127.0.0.2', host=lan.HOST):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cadata=self.trust)
        if pair:
            load_pair(ctx, pair)
        return await asyncio.open_connection('127.0.0.1', self.port, ssl=ctx,
                                             server_hostname=host, local_addr=(source, 0))

    async def fetch(self, pair, request=None, **kw):
        reader, writer = await self.connect(pair, **kw)
        try:
            writer.write(request or self.request)
            return await asyncio.wait_for(reader.read(), 2)
        finally:
            writer.close()

    async def test_only_approved_certificate_on_home_source(self):
        self.assertIn(b'403', await self.fetch(self.owner))
        self.service.approve(self.pin, 60)
        self.assertIn(b'403', await self.fetch(self.other))
        self.assertIn(b'403', await self.fetch(self.owner, source='127.0.0.3'))
        response = await self.fetch(self.owner)
        head, body = response.split(b'\r\n\r\n', 1)
        self.assertIn(b'200 OK', head)
        self.assertIn(b'no-store', head)
        self.assertIn(b"frame-ancestors 'none'", head)
        self.assertNotIn(b'Set-Cookie', head)
        self.assertEqual(body, build().encode())

    async def test_untrusted_identities_and_wrong_tls_host(self):
        self.service.approve(self.pin, 60)
        stranger = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, issue('Other issuer'))
        for pair, host, reason in [(None, lan.HOST, 'PEER_DID_NOT_RETURN_A_CERTIFICATE'),
                                   (stranger, lan.HOST, 'CERTIFICATE_VERIFY_FAILED'),
                                   (self.owner, 'untrusted.invalid', 'CALLBACK_FAILED')]:
            with self.subTest(reason=reason):
                with self.assertLogs('asyncio', level='ERROR') as errors:
                    try:
                        reply = await self.fetch(pair, host=host)
                    except (ConnectionError, ssl.SSLError):
                        pass  # OpenSSL can surface the TLS alert as a reset or EOF.
                    else:
                        self.assertEqual(reply, b'')
                self.assertEqual([record.exc_info[1].reason for record in errors.records], [reason])
        self.assertIn(b'200 OK', await self.fetch(self.owner))

    async def test_replacement_service_does_not_inherit_grant(self):
        self.service.approve(self.pin, 60)
        self.assertIn(b'200 OK', await self.fetch(self.owner))
        self.service.revoke()
        self.service = lan.Trial()
        self.addCleanup(self.service.revoke)
        self.port = await self.service.start(self.ctx)
        self.request = f'GET / HTTP/1.1\r\nHost: {lan.HOST}:{self.port}\r\n\r\n'.encode()
        self.assertIn(b'403', await self.fetch(self.owner))
        self.service.approve(self.other[0].fingerprint(hashes.SHA256()), 60)
        self.assertIn(b'403', await self.fetch(self.owner))
        self.assertIn(b'200 OK', await self.fetch(self.other))

    async def test_concurrent_start_cannot_leave_a_second_listener(self):
        trial = lan.Trial()
        self.addCleanup(trial.revoke)
        results = await asyncio.gather(trial.start(self.ctx), trial.start(self.ctx), return_exceptions=True)
        self.assertEqual(sum(isinstance(result, RuntimeError) for result in results), 1)
        self.assertEqual(sum(isinstance(result, int) for result in results), 1)

    async def test_revoke_while_starting(self):
        trial = lan.Trial()
        self.addCleanup(trial.revoke)
        start_server = asyncio.start_server
        ports = []

        async def stop_on_bind(*args, **kwargs):
            listener = await start_server(*args, **kwargs)
            ports.append(listener.sockets[0].getsockname()[1])
            trial.revoke()
            return listener

        with patch('asyncio.start_server', stop_on_bind), self.assertRaises(RuntimeError):
            await trial.start(self.ctx)
        with self.assertRaises(ConnectionRefusedError):
            await asyncio.open_connection('127.0.0.1', ports[0])

    async def test_no_alternate_paths_origins_or_forwarding(self):
        self.service.approve(self.pin, 60)
        for req in [self.request.replace(b'GET', b'POST'), self.request.replace(b' / ', b' /?id=x '),
                    self.request.replace(b' / ', b' /static/ '), self.request.replace(lan.HOST.encode(), b'other.invalid'),
                    *(self.request[:-2] + h + b'\r\n\r\n' for h in (
                        b'Host: duplicate', b'X-Forwarded-For: 127.0.0.2', b'Cookie: synthetic=1',
                        b'Forwarded: for=127.0.0.2', b'Authorization: Bearer example', b'Sec-Fetch-Site: cross-site'))]:
            with self.subTest(req=req):
                reply = await self.fetch(self.owner, req)
                self.assertIn(b'403', reply)
                self.assertTrue(reply.endswith(b'\r\n\r\n'))

    async def test_revoke_pending_connection_and_no_reapproval(self):
        self.service.approve(self.pin, 3600)
        with self.assertRaises(RuntimeError):
            self.service.approve(self.pin, 30)
        reader, writer = await self.connect(self.owner)
        writer.write(self.request[:-2])
        await writer.drain()
        self.service.revoke()
        try:
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b'')
        except ConnectionError:
            pass
        finally:
            writer.close()
        with self.assertRaises(RuntimeError):
            self.service.approve(self.pin, 30)
        with self.assertRaises(ConnectionRefusedError):
            await self.connect(self.owner)

    async def test_timeout_closes_listener(self):
        for seconds in (0, -1, 3601, True, float('nan')):
            with self.assertRaises(ValueError):
                self.service.approve(self.pin, seconds)
        self.service.approve(self.pin, 1)
        await asyncio.sleep(1.1)
        with self.assertRaises(ConnectionRefusedError):
            await self.connect(self.owner)
