"""B29 uses only synthetic socket, kernel and public certificate metadata here."""
import json
from unittest.mock import Mock

import pytest

from scripts import iphone_preflight as check


APP = 'LISTEN 0 2048 0.0.0.0:8443 0.0.0.0:*\n'
DOT = 'LISTEN 0 10 [::]:853 [::]:*\n'


@pytest.fixture
def host(monkeypatch):
    command = Mock(return_value=APP)
    monkeypatch.setattr(check.subprocess, 'check_output', command)
    monkeypatch.setattr(check, 'bind_policy', lambda: (1024, False))
    monkeypatch.setattr(check.entry, 'inspect', Mock(return_value={'local_443': 'not_observed'}))
    monkeypatch.setattr(check.entry, 'public_pem', Mock(return_value='synthetic'))
    monkeypatch.setattr(check.ssl, 'PEM_cert_to_DER_cert', lambda _: b'private')
    monkeypatch.setattr(check.entry, 'public_profile', lambda _: {'self_signed': True})
    return command


def test_empty_candidates_never_mean_available(host, capsys):
    assert check.main([]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['decision'] == 'HOLD'
    assert report['tcp'] == {str(p): 'not_observed' for p in (443, 853, 9443, 9444)}
    assert report['below_floor'] == [443, 853]
    assert report['effective_bind_service'] is False
    assert report['production_cert_reuse'] == 'excluded'
    assert 'private' not in json.dumps(report)
    check.entry.inspect.assert_called_once_with(False)
    for call in host.call_args_list:
        assert call.args[0][:2] == ['/usr/bin/ss', '-Hltn']


def test_loopback_and_ipv6_are_observed(host):
    host.return_value += DOT + 'LISTEN 0 1 127.0.0.1:9443 0.0.0.0:*\n'
    report = check.inspect()
    assert report['tcp'][853] == report['tcp'][9443] == 'observed'
    assert '127.0.0.1' not in json.dumps(report)
    assert report['decision'] == 'HOLD'


@pytest.mark.parametrize('raw', ['', DOT, APP * 2, APP + 'truncated', APP + DOT.replace('853', '1853'),
                                 APP + DOT.replace('LISTEN', 'ESTAB'), APP + DOT.replace('853', '443')])
def test_incomplete_or_inconsistent_socket_metadata(host, raw, capsys):
    host.return_value = raw
    assert check.main([]) == 1
    assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'preflight_not_verifiable'}


def test_changed_socket_rejects_snapshot(host):
    host.side_effect = [APP, APP + DOT]
    with pytest.raises(ValueError):
        check.inspect()


def test_policy_change_rejects_snapshot(host, monkeypatch):
    monkeypatch.setattr(check, 'bind_policy', Mock(side_effect=[(1024, False), (0, False)]))
    with pytest.raises(ValueError):
        check.inspect()


def test_no_cert_output_on_failure(host, capsys):
    check.entry.public_pem.side_effect = OSError('private name')
    assert check.main([]) == 1
    assert 'private' not in capsys.readouterr().out


@pytest.mark.parametrize('floor,mask,expected', [('0', '400', (0, True)), ('853', '200', (853, False)),
                                                ('1024', '0', (1024, False))])
def test_process_capability_not_assumed_from_uid(monkeypatch, floor, mask, expected):
    monkeypatch.setattr(check.Path, 'read_text', Mock(side_effect=[floor, f'CapEff:\t{mask}\n']))
    assert check.bind_policy() == expected


@pytest.mark.parametrize('floor,status', [('-1', 'CapEff: 0'), ('65536', 'CapEff: 0'), ('1024', ''),
                                         ('1024', 'CapEff: 0\nCapEff: 1'), ('1024', 'CapEff: invalid')])
def test_bad_kernel_metadata(monkeypatch, floor, status):
    monkeypatch.setattr(check.Path, 'read_text', Mock(side_effect=[floor, status]))
    with pytest.raises(ValueError):
        check.bind_policy()


def test_existing_https_is_not_reuse_permission(host):
    host.return_value += 'LISTEN 0 10 *:443 *:*\n'
    check.entry.inspect.return_value = {'local_443': 'unverified_listener'}
    report = check.inspect()
    assert report['tcp'][443] == 'observed'
    assert report['decision'] == 'HOLD'


def test_no_address_or_handshake_options(host, capsys):
    with pytest.raises(SystemExit):
        check.main(['--tls-loopback'])
    host.assert_not_called()
    assert not capsys.readouterr().out


@pytest.mark.parametrize('bound,expected', [
    ('', 'not_observed'), ('0 0 127.0.0.1:9444 0.0.0.0:*\n', 'observed'),
    ('0 0 [::1]:9444 [::]:*\n', 'observed'), ('0 0 *:9444 *:*\n', 'observed'),
])
def test_resolver_bound_is_not_listening_or_admission(host, monkeypatch, capsys, bound, expected):
    run = Mock(return_value=check.subprocess.CompletedProcess([], 0, bound, ''))
    monkeypatch.setattr(check.subprocess, 'run', run)
    assert check.main(['--resolver-port']) == 2
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert report['decision'] == 'HOLD' and report['tcp']['9444'] == 'not_observed'
    assert report['resolver_9444'] == {'tcp_bound_inactive': expected, 'ingress_policy': 'unknown'}
    assert '127.0.0.1' not in raw and '::1' not in raw
    assert run.call_count == 2
    for call in run.call_args_list:
        assert call.args[0] == ['/usr/bin/ss', '-HntB', 'sport = :9444']


@pytest.mark.parametrize('outputs', [
    [('0 0 127.0.0.1:9444 0.0.0.0:*', ''), ('', '')],
    [('0 0 127.0.0.1:9444 0.0.0.0:*', ''), ('0 0 [::1]:9444 [::]:*', '')],
    [('0 0 *:9443 *:*', '')], [('LISTEN 0 2 *:9444 *:*', '')], [('private', '')],
    [('', 'unsupported or incomplete')],
])
def test_resolver_incomplete_or_changed_never_means_empty(host, monkeypatch, capsys, outputs):
    monkeypatch.setattr(check.subprocess, 'run', Mock(side_effect=[
        check.subprocess.CompletedProcess([], 0, out, err) for out, err in outputs]))
    assert check.main(['--resolver-port']) == 1
    assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'preflight_not_verifiable'}
