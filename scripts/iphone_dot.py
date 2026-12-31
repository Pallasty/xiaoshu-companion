"""B28 single-name DNS-over-TLS rehearsal. No listener, upstream or device profile."""
import asyncio
import ipaddress
import secrets
import socket
import ssl
import struct

from .iphone_lan import HOME_PEER, HOST, bounded_deadline


# Deliberately tiny wire subset: one literal IN question with RD, no extensions.
_NAME = b''.join(bytes([len(label)]) + label for label in HOST.encode('ascii').split(b'.')) + b'\0'
_QUERY = struct.pack('!5H', 0x0100, 1, 0, 0, 0) + _NAME
_A = struct.pack('!HH', 1, 1)
_EMPTY = (struct.pack('!HH', 28, 1), struct.pack('!HH', 65, 1))
_LOOPBACK = ipaddress.IPv4Address('127.0.0.1')
_RR = struct.pack('!HHHIH', 0xc00c, 1, 1, 0, 4) + _LOOPBACK.packed


def answer(request: bytes) -> bytes:
    """Only the trial A has an answer. AAAA and HTTPS have no alternative."""
    if request[2:-4] != _QUERY:
        raise ValueError('outside the trial question set')
    question = request[-4:]
    if question != _A and question not in _EMPTY:
        raise ValueError('unsupported type or class')
    # Authoritative, echo RD, no recursion available, TTL zero.
    record = _RR if question == _A else b''
    return request[:2] + struct.pack('!5H', 0x8500, 1, int(bool(record)), 0, 0) + request[12:] + record


def destination(request: bytes, response: bytes) -> str:
    """Match the whole fixed transcript, including transaction ID, before dialing."""
    if request[-4:] != _A or response != answer(request):
        raise ValueError('no verified trial destination')
    return str(ipaddress.IPv4Address(response[-4:]))


def _frame(message: bytes) -> bytes:
    return struct.pack('!H', len(message)) + message


async def _read_frame(reader: asyncio.StreamReader) -> bytes:
    size, = struct.unpack('!H', await reader.readexactly(2))
    if not 12 <= size <= 512:
        raise ValueError('outside trial frame limits')
    return await reader.readexactly(size)


async def serve_one(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, cutoff=None) -> None:
    """Test-only callback for one length-prefixed DNS question, never a forwarder."""
    try:
        if (socket.if_nameindex() != [(1, 'lo')] or not writer.get_extra_info('ssl_object')
                or writer.get_extra_info('peername')[0] != HOME_PEER):
            return
        loop = asyncio.get_running_loop()
        deadline = bounded_deadline(2, cutoff)
        async with asyncio.timeout_at(deadline):
            reply = _frame(answer(await _read_frame(reader)))
            if loop.time() >= deadline:
                return  # The timeout callback may not have run yet.
            writer.write(reply)
            await writer.drain()
    except (OSError, ValueError, asyncio.IncompleteReadError):
        pass  # No upstream, logging or response to unsupported questions.
    finally:
        writer.close()


async def resolve(port: int, trust: str) -> str:
    """Use a numeric bootstrap address and verify the separate resolver name."""
    if socket.if_nameindex() != [(1, 'lo')]:
        raise RuntimeError('isolated loopback required')
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.hostname_checks_common_name = False
    context.load_verify_locations(cadata=trust)
    request = secrets.token_bytes(2) + _QUERY + _A
    async with asyncio.timeout(3):
        reader, writer = await asyncio.open_connection(
            str(_LOOPBACK), port, ssl=context, server_hostname='resolver.invalid',
            local_addr=(HOME_PEER, 0), ssl_shutdown_timeout=1)
        try:
            writer.write(_frame(request))
            await writer.drain()
            return destination(request, await _read_frame(reader))
        finally:
            writer.close()
