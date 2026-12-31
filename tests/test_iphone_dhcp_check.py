"""Synthetic local networkd / resolved snapshots, no network or gateway."""
import json
import subprocess
from unittest.mock import Mock

import pytest

from scripts import iphone_dhcp_check as check


@pytest.fixture
def link(monkeypatch):
    monkeypatch.setattr(check, 'LAN_IDENTITY', '10.0.0.2')
    monkeypatch.setattr(check.socket, 'if_nametoindex', lambda name: 4)
    route = {'dev': 'private0', 'gateway': '10.0.0.1', 'protocol': 'dhcp', 'prefsrc': '10.0.0.2'}
    network = {
        'Name': 'private0', 'Index': 4, 'Type': 'ether',
        'AdministrativeState': 'configured', 'OperationalState': 'routable',
        'DNS': [{'Family': 2, 'Address': address, 'ConfigSource': 'DHCPv4',
                 'ConfigProvider': [10, 0, 0, 1]} for address in ([1, 1, 1, 1], [9, 9, 9, 9])],
    }
    data = {'routes': [route], 'link': network, 'resolved': 'Link 4 (private0): 1.1.1.1 9.9.9.9\n'}

    def local(args, **kwargs):
        assert kwargs['stderr'] == subprocess.DEVNULL and kwargs['timeout'] <= 5
        if args == ['/usr/sbin/ip', '-j', '-4', 'route', 'show', 'default']:
            return json.dumps(data['routes'])
        if args == ['/usr/bin/networkctl', '--json=short', '--no-pager', '--lines=0', 'status', '4']:
            return json.dumps(data['link'])
        assert args == ['/usr/bin/resolvectl', 'dns', '4']
        return data['resolved']

    monkeypatch.setattr(check.subprocess, 'check_output', local)
    return data


def test_gateway_provides_public_dns_but_is_not_the_resolver(link, capsys):
    assert check.main([]) == 2
    assert json.loads(capsys.readouterr().out) == {
        'decision': 'HOLD', 'scope': 'linux_link_only', 'dhcp_provider': 'gateway',
        'dns_count': 2, 'dns_targets': 'public_candidate_only', 'resolved_match': True,
    }


@pytest.mark.parametrize('address,kind', [
    ([10, 0, 0, 1], 'gateway_only'), ([10, 0, 0, 3], 'other_private_only'),
])
def test_local_targets_never_prove_phone_access(link, address, kind):
    servers = link['link']['DNS']
    servers.pop()
    servers[0]['Address'] = address
    link['resolved'] = 'Link 4 (private0): ' + '.'.join(map(str, address))
    report = check.inspect()
    assert report['dns_targets'] == kind and report['decision'] == 'HOLD'


def test_mixed_gateway_public_not_safe_fallback(link):
    link['link']['DNS'][0]['Address'] = [10, 0, 0, 1]
    link['resolved'] = 'Link 4 (private0): 10.0.0.1 9.9.9.9'
    assert check.inspect()['dns_targets'] == 'mixed'


@pytest.mark.parametrize('change', [
    lambda d: d['routes'].append(d['routes'][0]),
    lambda d: d['routes'][0].update(prefsrc='10.8.0.1'),
    lambda d: d['routes'][0].update(protocol='static'),
    lambda d: d['link'].update(Index=7),
    lambda d: d['link'].update(Name='changed'),
    lambda d: d['link'].update(Type='tun'),
    lambda d: d['link'].update(OperationalState='off'),
    lambda d: d['link'].update(AdministrativeState='pending'),
    lambda d: d['link'].update(DNS=[]),
    lambda d: d['link']['DNS'][0].update(ConfigSource='static'),
    lambda d: d['link']['DNS'][1].update(ConfigProvider=[10, 0, 0, 3]),
    lambda d: d['link']['DNS'][0].update(Family=10),
    lambda d: d['link']['DNS'][0].update(Address=[True, 1, 1, 1]),
    lambda d: d['link']['DNS'][0].update(Address=4),
    lambda d: d.update(resolved='Link 5 (private0): 1.1.1.1 9.9.9.9'),
    lambda d: d.update(resolved='Link 4 (private0): 9.9.9.9 1.1.1.1'),
    lambda d: d.update(resolved='Link 4 (private0): 1.1.1.1 9.9.9.9 ::1'),
])
def test_ambiguous_link_or_override_is_not_evidence(link, change, capsys):
    change(link)
    assert check.main([]) == 1
    assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'dhcp_not_verifiable'}


def test_drift_even_with_same_address_category_or_command_error(monkeypatch, capsys):
    for result in ([('1.1.1.1',), ('9.9.9.9',)], OSError('private0')):
        monkeypatch.setattr(check, 'snapshot', Mock(side_effect=result))
        assert check.main([]) == 1
        assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'dhcp_not_verifiable'}
