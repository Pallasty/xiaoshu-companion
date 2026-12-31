"""Mock sockets and service metadata; only ephemeral synthetic certificates."""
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
    assert report['public_certificate'] is None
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
    der = public_cert(ca=False, eku='SERVER_AUTH')
    pem = ssl.DER_cert_to_PEM_cert(der)
    monkeypatch.setattr(check, 'public_pem', lambda: pem)
    factory = MagicMock()
    monkeypatch.setattr(ssl, 'SSLContext', factory)
    ctx = factory.return_value
    peer = ctx.wrap_socket.return_value.__enter__.return_value
    peer.getpeercert.return_value = der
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


def public_cert(*, ca, eku, same_issuer=True):
    from datetime import datetime, timedelta, timezone
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    issuer = key if same_issuer else ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'private.invalid')])
    now = datetime.now(timezone.utc)
    builder = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
               .serial_number(1234567).public_key(key.public_key())
               .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=2))
               .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
               .add_extension(x509.SubjectAlternativeName([x509.DNSName('private.invalid')]), critical=False))
    if eku:
        builder = builder.add_extension(x509.ExtendedKeyUsage([getattr(ExtendedKeyUsageOID, eku)]),
                                        critical=False)
    return builder.sign(issuer, hashes.SHA256()).public_bytes(serialization.Encoding.DER)


@pytest.mark.parametrize('ca,eku,same_issuer', [(True, None, True), (False, 'SERVER_AUTH', False),
                                                (False, 'CLIENT_AUTH', True)])
def test_public_profile_is_not_a_grant(host, monkeypatch, ca, eku, same_issuer):
    der = public_cert(ca=ca, eku=eku, same_issuer=same_issuer)
    monkeypatch.setattr(check, 'verify_leaf', Mock(return_value=der))
    report = check.inspect(True)
    assert report['public_certificate'] == {
        'self_signed': same_issuer, 'ca_flag': ca, 'eku_present': bool(eku),
        'explicit_server_auth': eku == 'SERVER_AUTH', 'lifetime_days': 3,
    }
    assert report['decision'] == 'HOLD'
    assert 'iphone_trust' in report['unverified'] and 'independent_origin' in report['unverified']
    assert 'private.invalid' not in json.dumps(report)
    assert '1234567' not in json.dumps(report)


def test_only_a_single_regular_public_certificate(monkeypatch, tmp_path):
    cert = tmp_path / 'fixture.crt'
    pem = ssl.DER_cert_to_PEM_cert(public_cert(ca=True, eku=None))
    cert.write_text(pem)
    monkeypatch.setattr(check, 'CERT', cert)
    assert check.public_pem() == pem
    link = tmp_path / 'link'
    link.symlink_to(cert)
    monkeypatch.setattr(check, 'CERT', link)
    with pytest.raises(OSError):
        check.public_pem()
    monkeypatch.setattr(check, 'CERT', cert)
    for invalid in [pem + pem, 'not a certificate', pem[:-40], 'a' * 65537]:
        cert.write_text(invalid)
        with pytest.raises(ValueError):
            check.public_pem()


def test_invalid_public_profile_is_redacted_without_retry(host, monkeypatch, capsys):
    verify = Mock(return_value=b'private.invalid')
    monkeypatch.setattr(check, 'verify_leaf', verify)
    monkeypatch.setattr('sys.argv', ['inspect', '--tls-loopback'])
    assert check.main() == 1
    assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'entry_not_verifiable'}
    verify.assert_called_once_with()
