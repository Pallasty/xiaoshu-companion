"""No real origins, desktop or browser required."""
import json
import re
import zipfile

import pytest

from scripts.companion_legacy_phone import pack
from scripts.companion_trial import address, rules


def test_root_only():
    assert address('https://Example.invalid:443/') == 'https://example.invalid'
    assert address('https://example.invalid:1234') == 'https://example.invalid:1234'
    for bad in ('http://example.invalid', 'https://a@b', 'https://a?key', 'https://a/#work',
                'file:///tmp', 'https://a:0', 'https://a:65536', 'https://a/folder', 'https://a\\b'):
        with pytest.raises(ValueError):
            address(bad)


def test_only_original_entry_and_focus():
    origin = 'https://example.invalid:1234'
    config = json.loads(rules(origin))
    assert config[0]['action']['type'] == 'block'

    def allowed(url):
        return any(re.fullmatch(item['trigger']['url-filter'], url) for item in config[1:])

    for path in ('/', '/static/app.js?v=1', '/api/parent/advanced/unlock', '/api/parent/advanced/lock',
                 '/api/parent/advanced/status?member_id=demo', '/api/parent/freehand/focus'):
        assert allowed(origin + path)
    assert allowed('wss://example.invalid:1234/ws/companion')
    for path in ('/api/parent/freehand/sessions', '/api/parent/freehand/focus?x', '/api/parent/node_tasks',
                 '/api/household/history', '/api/parent/advanced/setup_passcode', '/api/parent/freehand/send'):
        assert not allowed(origin + path)
    assert not allowed('https://exampleXinvalid:1234/api/parent/freehand/focus')


def test_pack_reproducible_no_clobber(tmp_path):
    first, second = tmp_path/'a', tmp_path/'b'
    pack(first)
    pack(second)
    with pytest.raises(FileExistsError):
        pack(first)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert set(archive.namelist()) == {'__main__.py', 'trial.py', 'companion_trial.js.in'}
        js = archive.read('companion_trial.js.in')
        assert b'/*OLD*/' not in js and b'/*DESKTOP*/' not in js and b'/*ORIGIN*/' in js


def test_failure_labels_no_raw_error_or_page_text():
    from scripts.companion_trial import ISSUES, failure_text
    for code in ISSUES:
        message = failure_text(code, 403)
        assert message.startswith('【' + code)
        assert ('HTTP 403' in message) == (code in ('H1', 'H3'))
    assert failure_text('https://example.invalid/private') == failure_text('L3')
    assert 'HTTP 999' not in failure_text('H3', 999)


def test_local_branch_cannot_accept_typed_origin(tmp_path):
    from scripts.companion_trial import local_origin, show
    for url in ('https://example.invalid', local_origin() + '/other', 'http://127.0.0.1', 'https://localhost'):
        with pytest.raises(ValueError):
            show(url, str(tmp_path), local=True)


def test_local_pin_requires_single_owner_only_regular_file(tmp_path):
    from scripts.companion_trial import public_pin
    pin = tmp_path/'demo.local.crt'
    fixture = '-----BEGIN CERTIFICATE-----\nYWJj\n-----END CERTIFICATE-----\n'
    pin.write_text(fixture)
    pin.chmod(0o644)
    with pytest.raises(ValueError):
        public_pin(pin)
    pin.chmod(0o600)
    link = tmp_path/'link'
    link.symlink_to(pin)
    with pytest.raises(OSError):
        public_pin(link)
    for invalid in ('', fixture * 2, 'x' * 8193, fixture + 'unexpected'):
        pin.write_text(invalid)
        with pytest.raises(ValueError):
            public_pin(pin)
