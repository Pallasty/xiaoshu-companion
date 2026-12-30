"""No real sockets, certificates or production units in these checks."""
import json
import ssl
from unittest.mock import MagicMock, Mock

import pytest

from scripts import iphone_entry_check as check


@pytest.fixture
def host(monkeypatch):
    proc = MagicMock()
    proc.__truediv__.return_value.samefile.return_value = True
    service = Mock(return_value=({'MainPID': '42', 'InvocationID': 'private'}, proc))
    monkeypatch.setattr(check, 'service', service)
    monkeypatch.setattr(check.subprocess, 'check_output', Mock(return_value=(
        'LISTEN 0 2048 0.0.0.0:8443 0.0.0.0:* users:(("python",pid=42,fd=17))\n')))
    monkeypatch.setattr(check.socket, 'create_connection', MagicMock())
    return service


def test_metadata_only_by_default(host):
    report = check.inspect(False)
    assert report['decision'] == 'HOLD'
    assert report['local_443'] == 'not_observed'
    assert report['tls'] == 'not_checked'
    assert 'private' not in json.dumps(report)
    check.socket.create_connection.assert_not_called()


@pytest.mark.parametrize('text', ['', 'LISTEN 0 1 0.0.0.0:8443 *:* users:(("python",pid=420,fd=1))',
                                  'LISTEN 0 1 127.0.0.1:8443 *:* users:(("python",pid=42,fd=1))'])
def test_unknown_owner_or_binding_stops_before_tls(host, text):
    check.subprocess.check_output.return_value = text
    with pytest.raises(ValueError):
        check.inspect(True)
    check.socket.create_connection.assert_not_called()


def test_listener_alone_cannot_approve(host):
    check.subprocess.check_output.return_value += 'LISTEN 0 10 [::]:443 [::]:*\n'
    report = check.inspect(False)
    assert report['local_443'] == 'unverified_listener'
    assert report['decision'] == 'HOLD'


def test_changed_service_rejects_evidence(host):
    before, proc = host.return_value
    host.side_effect = [(before, proc), (dict(before, InvocationID='other'), proc)]
    with pytest.raises(ValueError):
        check.inspect(False)


def test_tls_only_verifies_san_and_exact_leaf(host, monkeypatch):
    pem = ssl.DER_cert_to_PEM_cert(b'example')
    monkeypatch.setattr(check, 'CERT', Mock(is_symlink=lambda: False, is_file=lambda: True,
                                            read_text=Mock(return_value=pem)))
    factory = MagicMock()
    monkeypatch.setattr(ssl, 'SSLContext', factory)
    ctx = factory.return_value
    peer = ctx.wrap_socket.return_value.__enter__.return_value
    peer.getpeercert.return_value = b'example'
    report = check.inspect(True)
    assert report['tls'] == 'pinned_leaf_and_lan_san_verified'
    assert report['decision'] == 'HOLD'
    factory.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations.assert_called_once_with(cadata=pem)
    assert ctx.hostname_checks_common_name is False
    check.socket.create_connection.assert_called_once_with(('127.0.0.1', 8443), timeout=3)
    assert ctx.wrap_socket.call_args.kwargs['server_hostname'] == '192.168.1.9'
    peer.sendall.assert_not_called()
    peer.write.assert_not_called()
    peer.getpeercert.return_value = b'wrong'
    with pytest.raises(ValueError):
        check.inspect(True)


def test_socket_drift_invalidates_snapshot(host, monkeypatch):
    monkeypatch.setattr(check, 'listeners', Mock(side_effect=[False, True]))
    with pytest.raises(ValueError):
        check.inspect(False)


def test_tls_failure_redacted_without_retry(host, monkeypatch, capsys):
    verify = Mock(side_effect=ssl.SSLCertVerificationError('private name'))
    monkeypatch.setattr(check, 'verify_leaf', verify)
    monkeypatch.setattr('sys.argv', ['inspect', '--tls-loopback'])
    assert check.main() == 1
    assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'entry_not_verifiable'}
    verify.assert_called_once_with()


def test_tls_option_requires_full_name(host, monkeypatch):
    monkeypatch.setattr('sys.argv', ['inspect', '--tls'])
    with pytest.raises(SystemExit):
        check.main()
    check.socket.create_connection.assert_not_called()
