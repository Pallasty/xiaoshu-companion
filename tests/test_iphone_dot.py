"""Offline wire cases for the single-name TLS rehearsal, not an iOS emulator."""
import asyncio
import struct
import unittest
from unittest.mock import Mock, patch

from scripts import iphone_dot as dot


NAME = b'\x0ciphone-trial\x07invalid\x00'
HEADER = bytes.fromhex('1234 0100 0001 0000 0000 0000')
A = HEADER + NAME + bytes.fromhex('0001 0001')


class WireTests(unittest.TestCase):
    def test_exact_address_zero_ttl_and_no_recursion(self):
        response = dot.answer(A)
        self.assertEqual(response, bytes.fromhex('1234 8500 0001 0001 0000 0000') + A[12:]
                         + bytes.fromhex('c00c 0001 0001 00000000 0004 7f000001'))
        self.assertEqual(dot.destination(A, response), '127.0.0.1')

    def test_no_alias_or_ipv6_alternative(self):
        for kind in (28, 65):
            request = HEADER + NAME + struct.pack('!HH', kind, 1)
            self.assertEqual(dot.answer(request), bytes.fromhex('1234 8500 0001 0000 0000 0000')
                             + request[12:])

    def test_not_a_general_resolver(self):
        for other in (b'\x01x' + NAME, b'\x07invalid\x00', b'\x0ciphone-other\x07invalid\x00',
                      b'\xc0\x0c', NAME.replace(b'\x0c', b'\x0b')):
            with self.subTest(other=other), self.assertRaises(ValueError):
                dot.answer(HEADER + other + A[-4:])

    def test_no_extra_questions_or_unsupported_wire_formats(self):
        for request in (b'', A[:-1], A + b'\0', A[:2] + b'\x81' + A[3:],
                        A[:5] + b'\x02' + A[6:], A[:-1] + b'\x03', A[:-4] + b'\0\xff\0\1'):
            with self.subTest(request=request), self.assertRaises(ValueError):
                dot.answer(request)

    def test_bad_response_never_becomes_a_connection_target(self):
        reply = dot.answer(A)
        for corrupt in (b'', reply[:-1], reply + b'\0', b'\0\0' + reply[2:],
                        reply[:-4] + b'\xc0\x00\x02\x01', A):
            with self.subTest(corrupt=corrupt), self.assertRaises(ValueError):
                dot.destination(A, corrupt)


class TransportGuards(unittest.IsolatedAsyncioTestCase):
    async def test_refuse_real_network_before_dial(self):
        with patch('socket.if_nameindex', return_value=[(1, 'lo'), (2, 'eth0')]), \
                patch('asyncio.open_connection') as dial:
            with self.assertRaises(RuntimeError):
                await dot.resolve(853, '')
            dial.assert_not_called()

    async def test_wrong_source_or_plaintext_stops_before_read(self):
        for tls, peer in [(None, '127.0.0.2'), (object(), '127.0.0.3')]:
            reader, writer = Mock(), Mock()
            writer.get_extra_info.side_effect = {'ssl_object': tls, 'peername': (peer, 0)}.get
            with patch('socket.if_nameindex', return_value=[(1, 'lo')]):
                await dot.serve_one(reader, writer)
            reader.readexactly.assert_not_called()
            writer.write.assert_not_called()
            writer.close.assert_called_once_with()

    async def test_frame_size_and_truncation(self):
        for data, expected in [(b'\0\x0b', ValueError), (b'\x02\x01', ValueError),
                               (b'\0\x0cshort', asyncio.IncompleteReadError)]:
            reader = asyncio.StreamReader()
            reader.feed_data(data)
            reader.feed_eof()
            with self.assertRaises(expected):
                await dot._read_frame(reader)
