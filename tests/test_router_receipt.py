import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from server.internet_router import InternetRouter


@pytest.fixture
def receipt(tmp_path,monkeypatch):
    path = tmp_path / 'router-status.json'
    monkeypatch.setenv('XIAOSHU_ROUTER_RECEIPT', str(path))
    monkeypatch.delenv('XIAOSHU_ROUTER_SSH', raising=False)
    monkeypatch.delenv('XIAOSHU_ROUTER_REBOOT', raising=False)
    return path


def test_readonly_status_and_expiry(receipt, monkeypatch):
    from server import router_receipt as r
    monkeypatch.setattr(r, 'require_mount', lambda path: None)
    status = {'reachable': True, 'uptime_s': 123, 'default_route': False, 'other': 'PRIVATE'}
    monkeypatch.setattr(r, 'now_ns', lambda: 10**11)
    r.write(receipt, status)
    assert 'PRIVATE' not in receipt.read_text()
    assert receipt.stat().st_mode & 0o777 == 0o600
    router = InternetRouter.configured_host()
    denied = AsyncMock(side_effect=AssertionError('must not invoke SSH'))
    monkeypatch.setattr(router, '_ssh', denied)
    assert asyncio.run(router.status()) == dict(configured=True, reachable=True, uptime_s=123,
                                               default_route=False, reboot_requires_confirmation=False)
    assert asyncio.run(router.reboot()) == 'disabled'
    for ns, ok in [(10**11 - 1, False), (16 * 10**10, True), (16 * 10**10 + 1, False)]:
        monkeypatch.setattr(r, 'now_ns', lambda: ns)
        assert (asyncio.run(router.status())['reachable'] is True) == ok
    denied.assert_not_called()


def test_no_fallback_or_reboot(receipt,monkeypatch):
    for key, value in [('XIAOSHU_ROUTER_REBOOT', '1'), ('XIAOSHU_ROUTER_SSH', 'admin@router'),
                       ('XIAOSHU_ROUTER_VIEW', '/tmp/other')]:
        monkeypatch.setenv(key, value)
        with pytest.raises(RuntimeError):
            InternetRouter.configured_host()
        monkeypatch.delenv(key)
    with pytest.raises(RuntimeError):
        InternetRouter.configured_host()  # no writable mount


@pytest.mark.parametrize('patch',[{'boot_id':'other'}, {'uptime_s':True}, {'default_route':1},
                                  {'received_ns':True}, {'extra':'PRIVATE'}])
def test_invalid_and_failure_drop_old(receipt,monkeypatch,patch):
    from server import router_receipt as r
    monkeypatch.setattr(r,'require_mount',lambda path: None)
    r.write(receipt,dict(reachable=True,uptime_s=20,default_route=True))
    data=json.loads(receipt.read_text())
    receipt.write_text(json.dumps(data | patch))
    assert r.read(receipt)=={}
    r.write(receipt,dict(reachable=None))
    assert 'uptime_s' not in receipt.read_text() and r.read(receipt)=={}
