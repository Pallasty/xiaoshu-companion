import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from server import app as api
from server.internet_router import InternetRouter
from server.freehand_sessions import FreehandSessions
from tests.test_daily_readonly_role_workflows import admin, connection, env, text_turn  # noqa: F401


@pytest.fixture
def local(env, tmp_path, monkeypatch):
    sid = '20261227-111111-abcdef'
    folder = tmp_path / 'sessions' / sid
    (folder / 'log').mkdir(parents=True)
    info = {'id': sid, 'cwd': '/demo', 'title': '任务跟踪', 'interactive': True}
    (folder / 'session.json').write_text(json.dumps(info))
    records = [dict(kind='user', text='<context>SECRET</context>问题'),
               dict(kind='tool_call', args='SECRET'), dict(kind='tool_result', text='SECRET'),
               dict(kind='reasoning', text='SECRET'), dict(kind='user', context_only=True, text='SECRET'),
               dict(kind='assistant', text='**进行中**'), dict(kind='user', text='SECRET'),
               dict(kind='rewind', users=1), dict(kind='turn_end', status='ok')]
    journal = folder / 'log/journal.jsonl'
    journal.write_text(''.join(json.dumps(r) + '\n' for r in records))
    (tmp_path / 'web.json').write_text(json.dumps({'url':'http://127.0.0.1:12345/?secret','token':'SECRET'}))
    fh = FreehandSessions(tmp_path, {'/demo'}, allow_send=True)
    monkeypatch.setattr(env.rt, 'freehand_sessions', fh)
    router = InternetRouter('demo@edge.invalid', allow_reboot=True)
    monkeypatch.setattr(env.rt.home_gateway, 'internet_router', router)
    return SimpleNamespace(sid=sid, router=router, fh=fh, folder=folder, journal=journal,
                           path='/api/parent/freehand/sessions', headers=admin(env)[1])


def test_real_summary_allowlist_and_unknown(env, local, monkeypatch):
    execute = AsyncMock(return_value=b'123456\n1\n')
    monkeypatch.setattr(local.router, '_ssh', execute)
    summary = asyncio.run(local.router.status())
    assert summary['uptime_s'] == 123456 and summary['default_route'] is True
    assert 'edge.invalid' not in str(summary)
    env.inventory.return_value = {'adapters': {'internet_router': summary}}
    with connection(env) as ws:
        replies = text_turn(ws, '帮我看看路由器状态')
    assert any('默认路由' in r.get('text', '') and '功放' not in r['text'] for r in replies)
    assert not env.calls
    execute.side_effect = TimeoutError()
    assert (asyncio.run(local.router.status()))['reachable'] is None
    assert not InternetRouter('-oProxyCommand=foo').configured


def test_router_reboot_is_explicit_single_use_and_never_retried(env, local, monkeypatch):
    path = '/api/parent/router/reboot'
    execute = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(local.router, '_ssh', execute)
    post = env.client.post
    assert post(path, json={}).status_code == 403
    assert post(path, headers=local.headers, json={'confirm': True}).status_code != 200
    nonce = post(path + '/prepare', headers=local.headers, json={}).json()['ticket']
    data = {'ticket': nonce, 'confirm': True}
    assert post(path, headers=admin(env)[1], json=data).status_code == 409
    execute.assert_not_awaited()
    assert post(path, headers=local.headers, json=data).json()['result'] == 'unknown'
    assert post(path, headers=local.headers, json=data).status_code == 409
    assert post(path + '/prepare', headers=local.headers, json={}).status_code == 409
    execute.assert_awaited_once()


def test_freehand_filtered_history_and_access(env, local):
    path = local.path
    assert env.client.get(path).status_code == 403
    rows = env.client.get(path, headers=local.headers).json()['sessions']
    assert rows[0]['id'] == local.sid
    result = env.client.get(path + '/' + local.sid, headers=local.headers)
    assert 'SECRET' not in result.text and '127.0.0.1' not in result.text
    assert [m['text'] for m in result.json()['messages']] == ['问题','**进行中**']
    local.fh.projects.clear()
    assert env.client.get(path + '/' + local.sid, headers=local.headers).status_code == 404
    assert not env.client.get(path, headers=local.headers).json()['sessions']


def test_freehand_natural_request_neither_delegates_nor_guesses(env, local):
    with connection(env) as ws:
        for token, expected in [('', '解锁'), (local.headers['X-Advanced-Token'], '1 个')]:
            events = text_turn(ws, '看看 Freehand 会话中的任务状态和进度', advanced_token=token)
            assert any(expected in e.get('text','') for e in events)
    assert not env.calls and not env.store.list_turns(member_id='dad')
    env.external.assert_not_awaited()
    env.inventory.assert_not_awaited()


def test_send_requires_exact_confirmation_no_retry(env, local, monkeypatch):
    path = local.path + '/' + local.sid + '/message'
    post = env.client.post
    send = AsyncMock(return_value='queued')
    monkeypatch.setattr(local.fh, 'send', send)
    data = {'text': '请汇报当前进展'}
    assert post(path + '/prepare', headers=local.headers, json={'text':'/review'}).status_code == 400
    ticket = post(path + '/prepare', headers=local.headers, json=data).json()['ticket']
    confirmed = dict(data, ticket=ticket, confirm=True)
    assert post(path, headers=local.headers, json=dict(confirmed, text='别的任务')).status_code == 409
    send.assert_not_awaited()
    reply = post(path, headers=local.headers, json=confirmed)
    assert reply.json()['result'] == 'queued'
    assert post(path, headers=local.headers, json=confirmed).status_code == 409
    send.assert_awaited_once_with(local.sid, data['text'])


def test_router_voice_cannot_dispatch_or_escalate(env, local, monkeypatch):
    execute = AsyncMock()
    monkeypatch.setattr(local.router, '_ssh', execute)
    with connection(env) as ws:
        events = text_turn(ws, '帮我重新启动路由器', advanced_token=local.headers['X-Advanced-Token'])
    assert any(e.get('decision') == 'router_confirmation_required' for e in events)
    execute.assert_not_awaited()
    env.external.assert_not_awaited()
    env.control.assert_not_awaited()
    assert not env.calls


def test_freehand_read_is_not_send_permission(env, local):
    api._save_member_advanced_overrides({'dad': {'desktop_agent_enabled': False}})
    rows = env.client.get(local.path, headers=local.headers)
    assert rows.headers['cache-control'] == 'no-store' and rows.json()['can_send'] is False
    assert env.client.post(local.path+'/'+local.sid+'/message/prepare', headers=local.headers,
                           json={'text': '任务进度'}).status_code == 409
    env.store.set_member_agent_policy('dad', allow_node_tasks=False)
    assert env.client.get(local.path, headers=local.headers).status_code == 403


def test_native_send_forwards_only_explicit_text_once(local, monkeypatch):
    import httpx
    calls = []

    async def submit(client, url, **kw):
        calls.append(url)
        assert kw['json'] == {'text': 'hello', 'mode': 'queue'}
        assert kw['headers'] == {'Authorization': 'Bearer SECRET'}
        return httpx.Response(200, json={'result': 'started'})
    monkeypatch.setattr(httpx.AsyncClient, 'post', submit)
    assert asyncio.run(local.fh.send(local.sid,'hello')) == 'started'
    assert calls == ['http://127.0.0.1:12345/api/sessions/' + local.sid + '/message']
    (local.fh.home/'web.json').write_text(json.dumps({'url':'http://other:4444','token':'SECRET'}))
    assert not local.fh.can_send()


def test_freehand_unknown_does_not_repeat(env, local, monkeypatch):
    send = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(local.fh, 'send', send)
    post = env.client.post
    path = local.path + '/' + local.sid + '/message'
    data = {'text': '检查进度'}
    ticket = post(path + '/prepare', headers=local.headers, json=data).json()['ticket']
    confirmed = dict(data, ticket=ticket, confirm=True)
    assert post(path, headers=local.headers, json=confirmed).json()['result'] == 'unknown'
    assert post(path, headers=local.headers, json=confirmed).status_code == 409
    send.assert_awaited_once()


@pytest.mark.parametrize('restriction', [
    {'workflow': 'conversation'}, {'workflow': 'local_readonly'}, {'tools': ['home_status']},
])
def test_workflow_revocation_blocks_freehand_across_all_entries(env, local, monkeypatch, restriction):
    from tests.test_phase1_workflow_boundaries import configure

    path = local.path + '/' + local.sid
    data = {'text': '检查进度'}
    pending = env.client.post(path + '/message/prepare', headers=local.headers, json=data)
    assert pending.status_code == 200
    send = AsyncMock()
    monkeypatch.setattr(local.fh, 'send', send)
    configure(env, **restriction)
    assert env.client.get(local.path, headers=local.headers).status_code == 403
    assert env.client.get(path, headers=local.headers).status_code == 403
    assert env.client.post(path + '/message/prepare', headers=local.headers, json=data).status_code == 403
    confirmed = dict(data, ticket=pending.json()['ticket'], confirm=True)
    assert env.client.post(path + '/message', headers=local.headers, json=confirmed).status_code == 403
    send.assert_not_awaited()
    with connection(env) as ws:
        events = text_turn(ws, 'Freehand 会话进度', advanced_token=local.headers['X-Advanced-Token'])
        assert any('节点任务' in e.get('text', '') for e in events)
    assert not env.calls
