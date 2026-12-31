import json
from unittest.mock import Mock

import pytest

from scripts import iphone_dns_check as dns


HOST = 'entry.example.uk'


def empty(name, kind):
    return {'Status': 0, 'TC': False,
            'Question': [{'name': name + '.', 'type': kind}],
            'Authority': [{'name': name.split('.')[-1], 'type': 6}]}


def test_offline_default_and_invalid_names(monkeypatch, capsys):
    connect = Mock(side_effect=AssertionError)
    monkeypatch.setattr(dns.http.client, 'HTTPSConnection', connect)
    assert dns.main([]) == 2
    assert json.loads(capsys.readouterr().out)['decision'] == 'HOLD'
    for name in ('*.example.uk', 'a.example.uk/path', 'localhost', '192.168.1.10', 'x..test'):
        assert dns.main(['--public-name', name]) == 1
        assert name not in capsys.readouterr().out
    connect.assert_not_called()


def test_nodata_never_authorizes_or_skips_parent_caa():
    lookup = Mock(side_effect=empty)
    report = dns.inspect(HOST, lookup)
    assert report['decision'] == 'HOLD'
    assert set(report['public'].values()) == {'nodata'}
    assert [call.args[0] for call in lookup.call_args_list if call.args[1] == 257] == [
        HOST, 'example.uk', 'uk']
    assert ('_acme-challenge.' + HOST, 16) in [call.args for call in lookup.call_args_list]
    assert HOST not in json.dumps(report)


@pytest.mark.parametrize('patch', [
    {'TC': True}, {'Status': 2}, {'Authority': []}, {'Question': []},
    {'Question': [{'name': HOST, 'type': 28}]},
    {'Authority': [{'name': 'notexample.uk', 'type': 6}]},
    {'Question': [{'name': 'other.example.uk', 'type': 1}]},
    {'Status': 3, 'Answer': [{'name': HOST, 'type': 5}]},
])
def test_unverified_is_not_absence(patch):
    assert dns.classify(HOST, 1, empty(HOST, 1) | patch) == 'unknown'


def test_missing_and_alias_are_different():
    assert dns.classify(HOST, 1, empty(HOST, 1) | {'Status': 3}) == 'nxdomain'
    alias = {'Answer': [{'name': HOST, 'type': 5, 'data': 'target.example.uk.'}]}
    assert dns.classify(HOST, 1, empty(HOST, 1) | alias) == 'alias'


def test_present_or_failed_queries_never_leak(monkeypatch, capsys):
    def lookup(name, kind):
        if kind == 28:
            raise TimeoutError('sensitive-detail')
        return empty(name, kind) | {'Answer': [{'name': name, 'type': kind, 'data': 'sensitive-detail'}]}
    monkeypatch.setattr(dns, 'query', lookup)
    assert dns.main(['--public-name', HOST]) == 1
    text = capsys.readouterr().out
    assert 'sensitive-detail' not in text and HOST not in text
    result = json.loads(text)['public']
    assert result['host.AAAA'] == 'unknown'
    assert result['challenge.TXT'] == result['host.HTTPS'] == result['caa.1'] == 'present'


@pytest.mark.parametrize('suffix', ['local', 'invalid', 'home.arpa', 'internal', 'localhost', 'test'])
def test_never_forward_private_or_rehearsal_suffix(monkeypatch, capsys, suffix):
    lookup = Mock(side_effect=AssertionError)
    monkeypatch.setattr(dns, 'query', lookup)
    assert dns.main(['--public-name', 'entry.site.' + suffix]) == 1
    assert 'entry.site' not in capsys.readouterr().out
    lookup.assert_not_called()


@pytest.mark.parametrize('status', [302, 403, 429])
def test_only_fixed_https_get_no_redirect_or_retry(monkeypatch, status):
    connect = Mock()
    conn = connect.return_value
    conn.getresponse.return_value.status = status
    monkeypatch.setattr(dns.http.client, 'HTTPSConnection', connect)
    with pytest.raises(ValueError):
        dns.query(HOST, 1)
    connect.assert_called_once_with('cloudflare-dns.com', timeout=5)
    conn.request.assert_called_once_with('GET', '/dns-query?name=entry.example.uk&type=1&do=true',
                                         headers={'Accept': 'application/dns-json'})
    conn.close.assert_called_once_with()
