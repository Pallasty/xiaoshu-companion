"""Real TLS, synthetic identity and network only. Run scripts/verify_iphone_lan.sh."""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import plistlib
import secrets
import socket
import ssl
import tempfile
import unittest
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import pkcs12
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from scripts import iphone_dot as dot
from scripts import iphone_identity as identity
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


class IdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / 'identity'
        self.password = secrets.token_urlsafe(24).encode('ascii')

    def test_single_encrypted_leaf_no_password_or_ca_in_profile(self):
        data = identity.prepare(self.state, self.password)
        profile = plistlib.loads(data)
        self.assertFalse(profile['PayloadRemovalDisallowed'])
        self.assertEqual(profile['PayloadType'], 'Configuration')
        item, = profile['PayloadContent']
        self.assertEqual(item['PayloadType'], 'com.apple.security.pkcs12')
        self.assertNotIn('Password', item)
        self.assertNotIn(self.password, data)
        with self.assertRaises(ValueError):
            pkcs12.load_key_and_certificates(item['PayloadContent'], None)
        key, leaf, extra = pkcs12.load_key_and_certificates(item['PayloadContent'], self.password)
        self.assertEqual(extra, [])
        self.assertEqual(leaf.public_key(), key.public_key())
        self.assertFalse(leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        purposes = leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        self.assertEqual(list(purposes), [ExtendedKeyUsageOID.CLIENT_AUTH])
        self.assertEqual(profile['RemovalDate'], leaf.not_valid_after_utc.replace(tzinfo=None))
        self.assertLessEqual(leaf.not_valid_after_utc - leaf.not_valid_before_utc, timedelta(days=7))
        self.assertFalse(identity.current(self.state, now=leaf.not_valid_after_utc))
        self.assertEqual(self.state.stat().st_mode & 0o777, 0o700)
        f, = self.state.iterdir()
        self.assertEqual(f.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(b'PRIVATE KEY', f.read_bytes())
        self.assertEqual(len(x509.load_pem_x509_certificates(f.read_bytes())), 2)

    def test_revoke_survives_reload_no_reissue(self):
        self.assertIsNone(identity.current(self.state))
        identity.prepare(self.state, self.password)
        self.assertIsNotNone(identity.current(self.state))
        for revoked in (False, True):
            if revoked:
                identity.revoke(self.state)
                identity.revoke(self.state)
                self.assertIsNone(identity.current(self.state))
            with self.assertRaises(FileExistsError):
                identity.prepare(self.state, self.password)

    def test_corrupt_or_public_state_denied(self):
        identity.prepare(self.state, self.password)
        f, = self.state.iterdir()
        f.chmod(0o644)
        self.assertIsNone(identity.current(self.state))
        f.chmod(0o600)
        f.write_bytes(b'bad')
        self.assertIsNone(identity.current(self.state))

    def test_missing_import_secret_produces_nothing(self):
        with self.assertRaises(ValueError):
            identity.prepare(self.state, b'')
        self.assertFalse(self.state.exists())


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
        # Model a phone trusting the HTTPS issuer and a service trusting only
        # a private client issuer. Neither side imports a system trust store.
        server_ca = issue('Ephemeral HTTPS CA')
        client_ca = issue('Ephemeral owner CA')
        self.server_trust = server_ca[0].public_bytes(serialization.Encoding.PEM).decode()
        self.owner = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, client_ca)
        self.other = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, client_ca)
        self.wrong_issuer = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, server_ca)
        self.pin = self.owner[0].fingerprint(hashes.SHA256())
        ctx = lan.server_context(client_ca[0].public_bytes(serialization.Encoding.PEM).decode())
        load_pair(ctx, issue(lan.HOST, ExtendedKeyUsageOID.SERVER_AUTH, server_ca))
        self.service = lan.Trial()
        self.ctx = ctx
        self.port = await self.service.start(ctx)
        self.addCleanup(self.service.revoke)
        self.request = f'GET / HTTP/1.1\r\nHost: {lan.HOST}:{self.port}\r\n\r\n'.encode()

    async def connect(self, pair, source='127.0.0.2', host=lan.HOST, *, trust=None, address='127.0.0.1'):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cadata=self.server_trust if trust is None else trust)
        if pair:
            load_pair(ctx, pair)
        return await asyncio.open_connection(address, self.port, ssl=ctx,
                                             server_hostname=host, local_addr=(source, 0))

    async def fetch(self, pair, request=None, **kw):
        reader, writer = await self.connect(pair, **kw)
        try:
            writer.write(request or self.request)
            return await asyncio.wait_for(reader.read(), 2)
        finally:
            writer.close()

    async def start_dot(self, name='resolver.invalid'):
        # Test fixture only. Separate synthetic trust, no phone or system roots.
        ca = issue('Ephemeral resolver CA')
        trust = ca[0].public_bytes(serialization.Encoding.PEM).decode()
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        load_pair(context, issue(name, ExtendedKeyUsageOID.SERVER_AUTH, ca))
        self.assertEqual(socket.if_nameindex(), [(1, 'lo')])
        server = await asyncio.start_server(dot.serve_one, '127.0.0.1', 0, ssl=context,
                                            ssl_handshake_timeout=2, ssl_shutdown_timeout=1)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        return server, server.sockets[0].getsockname()[1], trust

    async def test_dot_address_is_not_authorization(self):
        server, port, trust = await self.start_dot()
        with patch('socket.getaddrinfo', side_effect=AssertionError('unexpected DNS lookup')):
            address = await dot.resolve(port, trust)
            self.assertEqual(address, '127.0.0.1')
            self.assertIn(b'403', await self.fetch(self.owner, address=address))
            self.service.approve(self.pin, 60)
            reply = await self.fetch(self.owner, address=address)
            self.assertEqual(reply.split(b'\r\n\r\n', 1)[1], build().encode())
            self.assertIn(b'403', await self.fetch(self.other, address=address))
            self.assertIn(b'403', await self.fetch(self.owner, address=address, source='127.0.0.3'))
            server.close()
            await server.wait_closed()
            with self.assertRaises(ConnectionRefusedError):
                await dot.resolve(port, trust)
            # Losing DNS cannot recall an address. Revoke the web endpoint too.
            self.service.revoke()
            with self.assertRaises(ConnectionRefusedError):
                await self.fetch(self.owner, address=address)

    async def test_dot_rejects_wrong_resolver_name(self):
        _, port, trust = await self.start_dot(name=lan.HOST)
        # Server disconnect logging varies by event loop; check the client's TLS result.
        with self.assertRaises(ssl.SSLCertVerificationError) as error:
            await dot.resolve(port, trust)
        self.assertEqual(error.exception.verify_code, 62)  # Hostname mismatch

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
                                   (self.wrong_issuer, lan.HOST, 'CERTIFICATE_VERIFY_FAILED'),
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

    async def test_client_identity_round_trip_without_trust_anchors(self):
        # In-memory interoperability check, NOT a device provisioning API.
        password = secrets.token_urlsafe(32).encode('ascii')
        cert, key = self.owner
        bundle = pkcs12.serialize_key_and_certificates(
            b'trial', key, cert, None, serialization.BestAvailableEncryption(password))
        with self.assertRaises(ValueError):
            pkcs12.load_key_and_certificates(bundle, None)
        imported_key, leaf, extras = pkcs12.load_key_and_certificates(bundle, password)
        self.assertEqual(extras, [])
        self.assertEqual(leaf.fingerprint(hashes.SHA256()), self.pin)
        self.assertFalse(leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        purposes = leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        self.assertEqual(list(purposes), [ExtendedKeyUsageOID.CLIENT_AUTH])
        imported = (leaf, imported_key)
        self.assertIn(b'403', await self.fetch(imported))
        self.service.approve(self.pin, 60)
        self.assertIn(b'200 OK', await self.fetch(imported))
        self.assertIn(b'403', await self.fetch(imported, source='127.0.0.3'))

    async def test_client_issuer_not_trusted_for_server(self):
        # The root accepted by the server for client authentication must not
        # authenticate that server to the phone, even with the right hostname.
        client_roots = self.ctx.get_ca_certs(binary_form=True)
        self.assertEqual(len(client_roots), 1)
        self.service.approve(self.pin, 60)
        # The client rejects the chain before the server can receive its
        # identity. Account for the resulting peer disconnect in asyncio.
        with self.assertLogs('asyncio', level='ERROR') as errors:
            with self.assertRaises(ssl.SSLCertVerificationError):
                await self.fetch(self.owner, trust=client_roots[0])
            self.assertIn(b'200 OK', await self.fetch(self.owner))
        self.assertEqual(len(errors.records), 1)
        self.assertIsInstance(errors.records[0].exc_info[1], (ConnectionResetError, ssl.SSLError))

    async def test_profile_revocation_denies_existing_and_future_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'identity'
            pw = secrets.token_urlsafe(24).encode('ascii')
            profile = plistlib.loads(identity.prepare(state, pw))
            key, cert, _ = pkcs12.load_key_and_certificates(profile['PayloadContent'][0]['PayloadContent'], pw)
            pair = (cert, key)
            root, pin = identity.current(state)
            tls = lan.server_context(root)
            # Replace only the simulated HTTPS identity, never the real PWA.
            ca = issue('HTTPS only')
            self.server_trust = ca[0].public_bytes(serialization.Encoding.PEM).decode()
            load_pair(tls, issue(lan.HOST, ExtendedKeyUsageOID.SERVER_AUTH, ca))
            self.service.revoke()
            self.service = lan.Trial(identity_state=state)
            self.addCleanup(self.service.revoke)
            self.port = await self.service.start(tls)
            self.request = f'GET / HTTP/1.1\r\nHost: {lan.HOST}:{self.port}\r\n\r\n'.encode()
            self.assertIn(b'403', await self.fetch(pair))
            self.service.approve(pin, 60)
            self.assertIn(b'200 OK', await self.fetch(pair))
            reader, writer = await self.connect(pair)
            writer.write(self.request[:-2])
            await writer.drain()
            identity.revoke(state)
            writer.write(b'\r\n')
            await writer.drain()
            self.assertIn(b'403', await reader.read())
            writer.close()
            self.assertIn(b'403', await self.fetch(pair))
            self.service.revoke()
            with self.assertRaises(ConnectionRefusedError):
                await self.connect(pair)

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
