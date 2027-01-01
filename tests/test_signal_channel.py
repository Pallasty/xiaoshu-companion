"""Anonymous status-only transport and bounded one-shot source reads."""
import socket
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.signal_channel import SignalClient, provide


@pytest.mark.parametrize('limit', [None, True, 0, -1, 301, 1.5])
def test_source_requires_finite_scope(limit):
    with pytest.raises(ValueError):
        with provide(lambda: pytest.fail('unexpected read'), limit=limit):
            pytest.fail('invalid source budget accepted')


def test_limit_applies_to_all_requests_even_racing():
    reads = []

    def source():
        reads.append(1)
        return dict(activity='running', updated=100+len(reads))

    with provide(source, limit=3) as endpoint:
        request = SignalClient(endpoint)
        assert not reads

        def attempt(_):
            try:
                return request()['updated']
            except ValueError:
                return 0

        with ThreadPoolExecutor(max_workers=4) as workers:
            assert sorted(workers.map(attempt, range(5))) == [0, 0, 101, 102, 103]
        assert len(reads) == 3


def test_a_selector_or_path_is_never_accepted():
    with provide(lambda: pytest.fail('unexpected read'), limit=2) as endpoint:
        endpoint.settimeout(1)
        endpoint.sendall(b'?elsewhere')
        assert endpoint.recv(64) == b''


@pytest.mark.parametrize('refusal', ['extra', 'unavailable'])
def test_source_failure_does_not_retry_or_send_details(refusal):
    attempts = []

    def fail():
        attempts.append(1)
        if refusal == 'extra':
            return {'updated': 123, 'activity': 'idle', 'title': 'SENSITIVE'}
        raise OSError('SENSITIVE')

    with provide(fail, limit=3) as endpoint:
        reader = SignalClient(endpoint)
        for _ in range(2):
            with pytest.raises(ValueError, match='^work signal unavailable$'):
                reader()
        assert len(attempts) == 1


def test_shutdown_retires_inherited_endpoint():
    with provide(lambda: pytest.fail('unexpected read'), limit=2) as endpoint:
        duplicate = socket.socket(fileno=endpoint.dup().detach())
    with duplicate, pytest.raises(ValueError):
        SignalClient(duplicate)()
