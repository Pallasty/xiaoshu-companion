"""Single-use client identity. No phone API, listeners, automatic enrollment or approval."""
import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import plistlib
import stat
import uuid

from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import pkcs12
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

STATE = Path.home() / '.xiaoshu-iphone-b23'
TITLE = 'Xiaoshu B23 - Client Identity'


def _issue(name, start, end, issuer=None):
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    ca = issuer is None
    cert = (x509.CertificateBuilder().subject_name(subject)
            .issuer_name(subject if ca else issuer[0].subject)
            .serial_number(x509.random_serial_number()).public_key(key.public_key())
            .not_valid_before(start).not_valid_after(end)
            .add_extension(x509.BasicConstraints(ca, 0 if ca else None), critical=True)
            .add_extension(x509.KeyUsage(not ca, False, False, False, False, ca, ca, False, False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False))
    if not ca:
        cert = (cert.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer[0].public_key()),
                               critical=False))
    return cert.sign(key if ca else issuer[1], hashes.SHA256()), key


def prepare(state, password):
    """Reserve a new slot; only the encrypted, removable profile leaves memory for delivery."""
    if not isinstance(password, bytes) or len(password) < 16:
        raise ValueError('A private import passphrase is required')
    state.mkdir(mode=0o700, exist_ok=False)
    if not _private(state.lstat(), stat.S_IFDIR | 0o700):
        raise PermissionError('Private storage unavailable')
    start = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(minutes=1)
    end = start + timedelta(days=7)
    issuer = _issue('Xiaoshu B23 client issuer', start, end)
    leaf, key = _issue(TITLE, start, end, issuer)
    bundle = pkcs12.serialize_key_and_certificates(
        b'Xiaoshu B23', key, leaf, None, serialization.BestAvailableEncryption(password))
    identifier = 'local.xiaoshu.b23.' + uuid.uuid4().hex
    profile = plistlib.dumps({
        'PayloadType': 'Configuration', 'PayloadVersion': 1, 'PayloadUUID': str(uuid.uuid4()),
        'PayloadIdentifier': identifier, 'PayloadDisplayName': TITLE,
        'PayloadRemovalDisallowed': False, 'RemovalDate': end.replace(tzinfo=None),
        'PayloadContent': [{
            'PayloadType': 'com.apple.security.pkcs12', 'PayloadVersion': 1,
            'PayloadUUID': str(uuid.uuid4()), 'PayloadIdentifier': identifier + '.identity',
            'PayloadDisplayName': TITLE, 'PayloadCertificateFileName': 'Xiaoshu-B23.p12',
            'PayloadContent': bundle,
        }],
    })
    # No signing key, import password, client key or mobileconfig on disk.
    with os.fdopen(os.open(state / 'identity.pem', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        for cert in (issuer[0], leaf):
            f.write(cert.public_bytes(serialization.Encoding.PEM))
        f.flush()
        os.fsync(f.fileno())
    if current(state) is None:
        raise PermissionError('Invalid public registration')
    return profile


def _private(info, mode):
    return info.st_uid == os.geteuid() and info.st_mode == mode


def current(state, *, now=None):
    """Only public trust and a pin, never an authorization. Missing or invalid means denied."""
    try:
        if not _private(state.lstat(), stat.S_IFDIR | 0o700):
            return None
        fd = os.open(state / 'identity.pem', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as f:
            info = os.fstat(fd)
            if not _private(info, stat.S_IFREG | 0o600) or info.st_nlink != 1 or info.st_size > 8192:
                return None
            root, leaf = x509.load_pem_x509_certificates(f.read(8192))
        now = now or datetime.now(timezone.utc)
        for cert in (root, leaf):
            if not cert.not_valid_before_utc <= now < cert.not_valid_after_utc:
                return None
            cert.verify_directly_issued_by(root)
        if not root.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
            return None
        if leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
            return None
        if list(leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value) != [ExtendedKeyUsageOID.CLIENT_AUTH]:
            return None
        if (state / 'revoked.pem').exists() or not os.path.samestat(info, (state / 'identity.pem').lstat()):
            return None
        return root.public_bytes(serialization.Encoding.PEM).decode('ascii'), leaf.fingerprint(hashes.SHA256())
    except (OSError, ValueError, TypeError, InvalidSignature, UnsupportedAlgorithm, x509.ExtensionNotFound):
        return None


def revoke(state):
    """Retire this one local slot, including across restarts. Does not touch iOS."""
    if not _private(state.lstat(), stat.S_IFDIR | 0o700):
        raise PermissionError('Unsafe identity directory')
    try:
        (state / 'identity.pem').rename(state / 'revoked.pem')
    except FileNotFoundError:
        if not (state / 'revoked.pem').is_file():
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'revoke'))
    if parser.parse_args().action == 'revoke':
        revoke(STATE)
    print('registered-not-approved' if current(STATE) else 'unavailable')
