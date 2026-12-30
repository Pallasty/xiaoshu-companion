"""The inspection only classifies metadata; no real service calls in these tests."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts import release_admission as audit


def test_no_raw_values_or_inferred_release_permission(tmp_path):
    env = dict(SSH_AUTH_SOCK='/private/socket', XIAOSHU_ROUTER_SSH='private@host',
               XIAOSHU_ROUTER_REBOOT='1', XIAOSHU_FREEHAND_SEND='1', XIAOSHU_PRESENCE_DB='/private/session.db',
               XIAOSHU_AB_DB='/private/family.db', XIAOSHU_NODE_REGISTRY='bad')
    result = audit.assess(env, tmp_path, True, True, {})
    assert result['decision'] == 'HOLD' and not result['anonymous_loopback']
    assert result['inventory']['node_registry']['metadata'] == 'invalid_path'
    assert {'shared_mount_namespace', 'inherited_ssh_agent', 'direct_router_ssh',
            'must_preserve_confirmed_reboot', 'must_preserve_freehand_submit',
            'replace_direct_presence_database'} <= set(result['incompatibilities'])
    assert not any(s in json.dumps(result) for s in ['/private/', 'private@host', str(tmp_path)])


def test_metadata_never_opens_credentials(tmp_path, monkeypatch):
    path = tmp_path / 'private.key'
    path.write_bytes(b'opaque')
    path.chmod(0o600)
    monkeypatch.setattr(Path, 'open', Mock(side_effect=AssertionError('read forbidden')))
    assert audit.metadata('private_ro', path) == 'present'
    path.chmod(0o644)
    assert audit.metadata('private_ro', path) == 'review_permissions'
    link = tmp_path / 'link'
    link.symlink_to(path)
    assert audit.metadata('rw_db', link) == 'review_link'
    assert audit.metadata('rw_db', tmp_path / 'missing') == 'missing'
    assert audit.metadata('rw_db', tmp_path) == 'invalid_file'


@pytest.mark.parametrize('status,expected', [(401, 'authentication_required'), (200, 'unexpected_status'),
                                              (302, 'unexpected_status')])
def test_anonymous_ha_check_never_authenticates_or_follows(monkeypatch, status, expected):
    connect = Mock()
    monkeypatch.setattr(audit.http.client, 'HTTPConnection', connect)
    peer = connect.return_value
    peer.getresponse.return_value.status = status
    assert audit.health('ha_tunnel') == expected
    connect.assert_called_once_with('127.0.0.1', 18123, timeout=2)
    peer.request.assert_called_once_with('GET', '/healthz')
    peer.getresponse.return_value.read.assert_not_called()
    peer.close.assert_called_once()


def fake_service(tmp_path, monkeypatch):
    (tmp_path / 'ns').mkdir()
    (tmp_path / 'ns/mnt').symlink_to('/proc/self/ns/mnt')
    (tmp_path / 'root').symlink_to('/')
    (tmp_path / 'environ').write_bytes(b'HOME=/tmp\0XIAOSHU_AB_HTTP_URL=http://private\0')
    service = Mock(return_value=({'MainPID': 'fixture'}, tmp_path))
    monkeypatch.setattr(audit, 'service', service)
    monkeypatch.setattr(audit, 'units', lambda *args: {'ActiveState':'active'})
    monkeypatch.setattr(Path, 'home', lambda: Path('/tmp'))
    return service


def test_default_offline_and_custom_endpoints_not_probed(tmp_path, monkeypatch):
    fake_service(tmp_path, monkeypatch)
    checks = Mock(return_value='http_ok')
    monkeypatch.setattr(audit, 'health', checks)
    assert audit.inspect(False)['decision'] == 'HOLD'
    checks.assert_not_called()
    assert audit.inspect(True)['anonymous_loopback']['ab'] == 'custom_configuration'
    assert len(checks.call_args_list) == 3 and all(c.args != ('ab',) for c in checks.call_args_list)


def test_changed_invocation_or_unavailable_service_fails_closed(tmp_path, monkeypatch, capsys):
    service = fake_service(tmp_path, monkeypatch)
    service.side_effect = [({'InvocationID':'old'}, tmp_path), ({'InvocationID':'new'}, tmp_path)]
    monkeypatch.setattr(sys, 'argv', ['admission'])
    assert audit.main() == 1
    service.side_effect = subprocess.TimeoutExpired('sensitive', 1)
    assert audit.main() == 1
    for line in capsys.readouterr().out.splitlines():
        assert json.loads(line) == {'decision':'HOLD', 'error':'baseline_not_verifiable'}


def test_freehand_discovery_is_private_metadata_not_liveness(tmp_path, monkeypatch):
    home = tmp_path / 'custom'
    home.mkdir(mode=0o700)
    (home / 'sessions').mkdir()
    state = home / 'web.json'
    env = dict(FREEHAND_HOME=str(home), XIAOSHU_FREEHAND_SEND='1')

    def check(expected):
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'open', Mock(side_effect=AssertionError('must not read state')))
            report = audit.assess(env, tmp_path, False, True, {})
        assert report['decision'] == 'HOLD' and report['anonymous_loopback'] == {}
        assert report['inventory']['freehand_submit'] == {'role': 'broker', 'metadata': expected}
        assert 'must_preserve_freehand_submit' in report['incompatibilities']
        assert ('review_freehand_submit' in report['incompatibilities']) == (expected != 'present')
        assert str(home) not in json.dumps(report)

    check('missing')
    state.write_bytes(b'not even JSON')
    for mode in (0o644, 0o400, 0o700):
        state.chmod(mode)
        check('review_permissions')
    state.chmod(0o600)
    check('present')  # metadata only, not a claim that the endpoint works
    home.chmod(0o755)
    check('review_permissions')
    home.chmod(0o700)
    alias = home / 'alias'
    alias.hardlink_to(state)
    check('review_permissions')
    state.unlink()
    state.symlink_to(alias)
    check('review_link')
    state.unlink()
    alias.rename(state)
    (tmp_path / '.freehand').symlink_to(home, target_is_directory=True)
    del env['FREEHAND_HOME']
    check('review_link')
