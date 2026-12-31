"""Synthetic iproute2 metadata only; no real endpoints, packets or router commands."""
import json
from unittest.mock import Mock

import pytest

from scripts import iphone_route_check as check


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setattr(check, 'LAN_IDENTITY', '10.0.0.5')
    data = {
        ('-d', 'link'): [{'ifname': 'home', 'link_type': 'ether'},
                         {'ifname': 'secret', 'linkinfo': {'info_kind': 'ovpn'}}],
        ('addr',): [{'ifname': 'home', 'addr_info': [
            {'local': '10.0.0.5'}, {'local': 'fe80::1'}]}],
        ('-4', 'route', 'show', 'default'): [{'dev': 'home', 'gateway': '10.0.0.1'}],
        ('-4', 'route', 'get', '1.1.1.1'): [{'dev': 'secret', 'prefsrc': '10.8.0.2'}],
        ('-6', 'route', 'get', '2606:4700:4700::1111'): [{'dev': 'home', 'prefsrc': 'fe80::1'}],
    }
    monkeypatch.setattr(check, '_ip', lambda *args: data[args])
    return data


def test_policy_tunnel_overrides_main_default_and_redacts(routes):
    report = check.inspect()
    assert report['decision'] == 'HOLD'
    assert report['main_v4_lan'] is True
    assert report['ipv4'] == 'tunnel'
    assert report['ipv6'] == 'link_local_source'
    assert report['lan_global_v6'] is False
    assert report['wan_exclusive'] == 'unknown'
    assert not any(x in json.dumps(report) for x in ('secret', '10.', 'fe80', 'ovpn'))


def test_matching_lan_is_not_wan_or_phone_proof(routes):
    routes[('-4', 'route', 'get', '1.1.1.1')] = [{'dev': 'home', 'prefsrc': '10.0.0.5'}]
    routes[('-6', 'route', 'get', '2606:4700:4700::1111')] = []
    report = check.inspect()
    assert report['ipv4'] == 'lan_interface'
    assert report['ipv6'] == 'unknown'
    assert report['wan_exclusive'] == 'unknown' and report['decision'] == 'HOLD'


def test_no_guess_on_unknown_interface(routes):
    routes[('-d', 'link')][1]['linkinfo'] = {'info_kind': 'private-label'}
    assert check.inspect()['ipv4'] == 'other_interface'
    routes[('addr',)] = []
    with pytest.raises(ValueError):
        check.inspect()


def test_snapshot_drift_or_failure_never_leaks(monkeypatch, capsys):
    for samples in (({'ipv4': 'tunnel'}, {'ipv4': 'lan_interface'}), OSError('private-label')):
        monkeypatch.setattr(check, 'snapshot', Mock(side_effect=samples))
        assert check.main([]) == 1
        assert json.loads(capsys.readouterr().out) == {'decision': 'HOLD', 'error': 'route_not_verifiable'}


def test_stable_result_still_holds(routes, capsys):
    assert check.main([]) == 2
    assert json.loads(capsys.readouterr().out)['wan_exclusive'] == 'unknown'


def test_only_fixed_local_ip_queries(monkeypatch):
    # Missing LAN identity must stop before evaluating route data, without any fallback.
    run = Mock(return_value=b'[]')
    monkeypatch.setattr(check.subprocess, 'check_output', run)
    with pytest.raises(ValueError):
        check.snapshot()
    run.assert_called_once_with(['/usr/sbin/ip', '-j', 'addr'], timeout=4,
                                stderr=check.subprocess.DEVNULL)
