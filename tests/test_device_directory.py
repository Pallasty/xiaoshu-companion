"""Only synthetic adapters and ephemeral households; never touch the real network."""
import pytest

from server import app as api
from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn  # noqa: F401
from tests.test_status_snapshot import snapshot

PATH = '/api/parent/device-directory'


def evidence():
    return {'adapters': {
        'internet_router': {'configured': True, 'reachable': None, 'reboot_requires_confirmation': True},
        'onkyo': {'reachable': True, 'tcp_responding': False, 'host': 'private-host', 'checked_at': 123,
                  'zones': [{'wired': True, 'room_name': '客厅'}, {'wired': False, 'room_name': '厨房'}]},
        'home_assistant': {'configured': True, 'reachable': True, 'entities_count': 42, 'detail': 'private'},
        'home_assistant_mcp': {'configured': False, 'endpoint': 'private'},
        'mqtt': {'configured': True, 'broker': 'private'},
    }, 'recent_audit': ['private']}


def test_directory_is_read_only_scoped_and_does_not_count_virtual_devices(env, monkeypatch):
    env.inventory.return_value = evidence()
    phone = dict(kind='phone', online=True, room='living_room', id='private-phone')
    monkeypatch.setattr(api, '_local_terminal_inventory', lambda: [
        phone, dict(phone, id='second'), dict(phone, online=False, room='study'),
        dict(phone, kind='private-kind', room='private-custom-room')])
    response = env.client.get(PATH, headers=admin(env)[1])
    assert response.status_code == 200 and 'no-store' in response.headers['cache-control']
    assert 'private' not in response.text and '厨房' not in response.text
    entries = response.json()['entries']
    assert len(entries) == 7
    assert all(r['source'] and r['aliases'] and r['capabilities'] and r['access'] for r in entries)
    devices = {r['key']: r for r in entries}
    assert devices['onkyo']['rooms'] == ['客厅'] and devices['onkyo']['checked_at'] == 123
    assert '实时状态未确认' in devices['onkyo']['status']
    assert '未确认' in devices['internet_router']['status'] and '确认' in devices['internet_router']['access']
    assert '42 个实体' in devices['home_assistant']['status']
    assert devices['mqtt']['kind'] == 'service' and '在线' not in devices['mqtt']['status']
    assert [r['count'] for r in entries if r['name'] == '手机'] == [2]
    env.inventory.assert_awaited_once()
    env.control.assert_not_awaited()


def test_directory_rechecks_grant(env):
    assert env.client.get(PATH).status_code == 403
    env.inventory.assert_not_awaited()
    token, headers = admin(env)
    async def revoke(**kwargs):
        env.rt.revoke_advanced_token(token)
        return evidence()
    env.inventory.side_effect = revoke
    assert env.client.get(PATH, headers=headers).status_code == 403


def test_directory_policy(env, monkeypatch):
    monkeypatch.setattr(api, 'load_role_workflow', lambda role: dict(workflow='conversation', tools=[]))
    assert env.client.get(PATH, headers=admin(env)[1]).status_code == 403
    env.inventory.assert_not_awaited()


@pytest.mark.parametrize('question,expected', [('查看家庭设备目录', '42 个实体'), ('客厅有哪些设备？', '安桥功放'),
                                              ('书房有哪些设备', '未查到'), ('安桥功放状态', '实时状态未确认')])
def test_local_directory_questions(env, question, expected):
    env.inventory.return_value = evidence()
    with connection(env) as ws:
        result = snapshot(text_turn(ws, question))
    assert expected in result and 'private' not in result
    if '目录' not in question:
        assert '路由器' not in result and '42 个实体' not in result
    assert not env.calls
    env.inventory.assert_awaited_once()
    env.control.assert_not_awaited()


def test_unavailable_adapter_does_not_discard_verified_devices(env, monkeypatch):
    from unittest.mock import AsyncMock
    from server.home_gateway import HomeControlGateway
    gw = HomeControlGateway(onkyo=env.rt.onkyo)
    monkeypatch.setattr(env.rt, 'home_gateway', gw)
    monkeypatch.setattr(gw.onkyo, 'get_status', AsyncMock(side_effect=TimeoutError('private-host')))
    monkeypatch.setattr(gw.internet_router, 'status', AsyncMock(return_value={'configured': True, 'reachable': True}))
    response = env.client.get(PATH, headers=admin(env)[1])
    rows = {r['key']: r for r in response.json()['entries']}
    assert '未确认' in rows['onkyo']['status'] and 'private-host' not in response.text
    assert '可达' in rows['internet_router']['status']
    gw.internet_router.status.assert_awaited_once()


def test_mixed_commands_and_existing_self_checks():
    from server.status_snapshot import requested_status
    assert requested_status('小舒现在正常吗？') == ('assistant_status',)
    assert requested_status('重启主路由器') == ()
    assert requested_status('客厅有哪些设备，打开功放') == ()
    assert requested_status('为什么功放不在线') == ()
