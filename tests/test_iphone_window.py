"""Two real child processes, synthetic credentials, private Linux loopback only."""
import asyncio
import signal
import socket
import ssl
import unittest
from unittest.mock import Mock, patch

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.x509.oid import ExtendedKeyUsageOID

from scripts import iphone_dot as dot, iphone_lan as lan
from scripts.build_iphone_trial import build
from test_iphone_lan import issue, load_pair
from iphone_window import Window


class WindowGuards(unittest.IsolatedAsyncioTestCase):
    async def test_no_spawn_outside_sandbox(self):
        with patch('socket.if_nameindex', return_value=[(1, 'lo'), (2, 'eth0')]), \
                patch('asyncio.create_subprocess_exec') as spawn:
            with self.assertRaises(RuntimeError):
                await Window().start(2, '', '')
            spawn.assert_not_called()

    async def test_dns_withholds_reply_past_cutoff(self):
        writer = Mock()
        writer.get_extra_info.side_effect = {'ssl_object': object(), 'peername': (lan.HOME_PEER, 0)}.get
        loop = asyncio.get_running_loop()
        cutoff = loop.time() + 60

        async def late_question(reader):
            clock.return_value = cutoff
            return b'xx' + dot._QUERY + dot._A

        with patch('socket.if_nameindex', return_value=[(1, 'lo')]), \
                patch.object(loop, 'time', return_value=loop.time()) as clock, \
                patch.object(dot, '_read_frame', late_question):
            await dot.serve_one(None, writer, cutoff=cutoff)
        writer.write.assert_not_called()
        writer.close.assert_called_once_with()

    async def test_web_checks_cutoff_even_before_timer_runs(self):
        trial = lan.Trial()
        trial._listener = Mock()
        self.addCleanup(trial.revoke)
        loop = asyncio.get_running_loop()
        cutoff = loop.time() + 30
        pin = b'x' * 32
        for invalid in (True, float('nan'), float('inf'), loop.time()):
            with self.assertRaises(ValueError):
                trial.approve(pin, 60, cutoff=invalid)
        trial.approve(pin, 60, cutoff=cutoff)
        self.assertEqual(trial._timer.when(), cutoff)
        with patch.object(loop, 'time', return_value=cutoff):
            self.assertFalse(trial._allowed(None))

    async def test_shared_window_cannot_extend_local_deadline(self):
        loop = asyncio.get_running_loop()
        with patch.object(loop, 'time', return_value=100.0):
            self.assertEqual(lan.bounded_deadline(2, 900.0), 102.0)
            self.assertEqual(lan.bounded_deadline(60, 900.0), 160.0)

    async def test_invalid_windows_never_spawn(self):
        with patch('asyncio.create_subprocess_exec') as spawn:
            for seconds in (0, -1, True, 901, float('nan')):
                with self.assertRaises(ValueError):
                    await Window().start(seconds, '', '')
            spawn.assert_not_called()


@unittest.skipUnless(socket.if_nameindex() == [(1, 'lo')], 'requires private loopback namespace')
class WindowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.window = Window()
        self.addAsyncCleanup(self.window.stop)
        ca = issue('Ephemeral owner CA')
        self.owner = issue('owner', ExtendedKeyUsageOID.CLIENT_AUTH, ca)
        self.pin = self.owner[0].fingerprint(hashes.SHA256()).hex()
        self.trust = ca[0].public_bytes(serialization.Encoding.PEM).decode()

    async def exercise(self, seconds):
        await self.window.start(seconds, self.trust, self.pin)
        web, trust = self.window.endpoints['web']
        address = await dot.resolve(*self.window.endpoints['dns'])
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cadata=trust)
        load_pair(ctx, self.owner)
        request = f'GET / HTTP/1.1\r\nHost: {lan.HOST}:{web}\r\n\r\n'.encode()
        for complete in (True, False):
            reader, writer = await asyncio.open_connection(
                address, web, ssl=ctx, server_hostname=lan.HOST, local_addr=(lan.HOME_PEER, 0))
            self.addCleanup(writer.close)
            writer.write(request if complete else request[:-2])
            await writer.drain()
            if complete:
                self.assertEqual(await asyncio.wait_for(reader.read(), 2), lan.response(build().encode()))
            else:
                self.pending = reader
        self.assertFalse(self.pending.at_eof())
        self.assertTrue(all(p.returncode is None for p in self.window.children.values()))

    async def assert_stopped(self):
        await asyncio.wait_for(self.window.wait(), 4)
        try:
            self.assertEqual(await asyncio.wait_for(self.pending.read(), 1), b'')
        except ConnectionResetError:
            pass  # Process death may reset TLS instead of sending close_notify.
        for proc in self.window.children.values():
            self.assertIsNotNone(proc.returncode)
        for port, _ in self.window.endpoints.values():
            self.assertGreaterEqual(port, 1024)
            with self.assertRaises(ConnectionRefusedError):
                await asyncio.open_connection('127.0.0.1', port)
        with self.assertRaises(RuntimeError):
            await self.window.start(10, self.trust, self.pin)

    async def test_shared_expiry(self):
        await self.exercise(3)
        await self.assert_stopped()
        self.assertGreaterEqual(asyncio.get_running_loop().time(), self.window.deadline)
        self.assertEqual([p.returncode for p in self.window.children.values()], [0, 0])

    async def test_operator_stop_with_inflight_request(self):
        await self.exercise(60)
        await self.window.stop()
        await self.assert_stopped()

    async def crash(self, role):
        await self.exercise(60)
        victim = self.window.children[role]
        victim.kill()
        await self.assert_stopped()
        self.assertEqual(victim.returncode, -signal.SIGKILL)
        self.assertEqual(self.window.children['web' if role == 'dns' else 'dns'].returncode, 0)

    async def test_resolver_crash_closes_web(self):
        await self.crash('dns')

    async def test_web_crash_closes_resolver(self):
        await self.crash('web')

    async def test_unresponsive_resolver_is_reaped_on_stop(self):
        await self.exercise(60)
        dns = self.window.children['dns']
        dns.send_signal(signal.SIGSTOP)
        await self.window.stop()
        await self.assert_stopped()
        self.assertEqual(dns.returncode, -signal.SIGKILL)
        self.assertEqual(self.window.children['web'].returncode, 0)

    async def test_second_spawn_failure_reaps_first(self):
        original = asyncio.create_subprocess_exec

        async def fail_second(*args, **kwargs):
            if self.window.children:
                raise OSError('synthetic launch failure')
            return await original(*args, **kwargs)

        with patch('asyncio.create_subprocess_exec', fail_second), self.assertRaises(OSError):
            await self.window.start(60, self.trust, self.pin)
        first, = self.window.children.values()
        self.assertIsNotNone(first.returncode)
