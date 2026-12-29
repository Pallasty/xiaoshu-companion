"""Offline only: independent one-shot process, no SSH or network fixture."""
import asyncio
from contextlib import contextmanager
from pathlib import Path
import selectors
import socket
import subprocess
import sys
import tempfile
from unittest.mock import AsyncMock

import pytest

from server import router_receipt
from server.internet_router import InternetRouter
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401

REQUEST = 'f' * 32
URL = '/api/parent/router/rehearsal'
LIVE = '/api/parent/router/reboot'


@pytest.fixture
def folders():
    # Keep AF_UNIX paths below the Linux 108-byte limit.
    with tempfile.TemporaryDirectory(dir='/tmp') as short:
        view = Path(short) / 'view'
        view.mkdir(mode=0o700)
        yield view


@contextmanager
def armed(view):
    with subprocess.Popen([sys.executable, '-B', '-m', 'scripts.router_executor', str(view.parent)],
                          stdout=subprocess.PIPE, text=True, env={'PATH': '/usr/bin:/bin'}) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(3) and proc.stdout.readline() == 'ready\n'
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()


def approve(root, reference):
    result = subprocess.run([sys.executable, '-B', '-m', 'scripts.router_approval', str(root), 'approve'],
                            input=reference + '\n', text=True, capture_output=True, timeout=3,
                            env={'PATH': '/usr/bin:/bin'})
    assert result.returncode == 0


def test_private_process_once_and_cooldown(folders, monkeypatch):
    from server import router_executor as client
    monkeypatch.setattr(client, 'require_mount', lambda view: None)
    with armed(folders) as proc:
        endpoint = client.endpoint(folders)
        assert client.propose(endpoint, REQUEST)
        approve(folders.parent, client.reference(client.generation(endpoint), REQUEST))
        assert client.submit(endpoint, REQUEST) == 'simulated'
        assert proc.wait(3) == 0
        assert client.submit(endpoint, REQUEST) == 'unknown'
    assert not list(folders.iterdir())
    run = subprocess.run(proc.args, timeout=3, capture_output=True, env={'PATH': '/usr/bin:/bin'})
    assert run.returncode != 0 and b'ready' not in run.stdout


@pytest.mark.parametrize('bad', [b'', b'reboot', b'simulate-v1:other', b'x' * 10000])
def test_unrecognized_request_cannot_act(folders, bad):
    with armed(folders) as proc, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
        peer.settimeout(2)
        peer.connect(str(next(folders.iterdir())))
        peer.send(bad)
        peer.shutdown(socket.SHUT_WR)
        assert proc.wait(3) != 0
    with armed(folders):  # rejection does not reserve an action
        pass


def test_no_writable_socket_or_ssh_fallback(folders, monkeypatch):
    monkeypatch.setenv('XIAOSHU_ROUTER_REHEARSAL_VIEW', str(folders))
    for key in ('XIAOSHU_ROUTER_RECEIPT', 'XIAOSHU_ROUTER_SSH'):
        monkeypatch.setenv(key, str(folders) if key.endswith('RECEIPT') else 'router')
        with pytest.raises(RuntimeError):
            InternetRouter.configured_host()
        monkeypatch.delenv(key)
    monkeypatch.setattr(router_receipt, 'require_mount', lambda path: None)
    monkeypatch.setenv('XIAOSHU_ROUTER_RECEIPT', str(folders.parent / 'router-status.json'))
    with pytest.raises(RuntimeError):
        InternetRouter.configured_host()


@pytest.fixture
def device(folders, env, monkeypatch):
    from server import router_executor as client
    monkeypatch.setattr(client, 'require_mount', lambda view: None)
    monkeypatch.setattr(router_receipt, 'require_mount', lambda path: None)
    receipt = folders.parent / 'router-status.json'
    router_receipt.write(receipt, dict(reachable=True, uptime_s=123, default_route=True))
    monkeypatch.setenv('XIAOSHU_ROUTER_RECEIPT', str(receipt))
    monkeypatch.setenv('XIAOSHU_ROUTER_REHEARSAL_VIEW', str(folders))
    device = InternetRouter.configured_host()
    monkeypatch.setattr(env.rt.home_gateway, 'internet_router', device)
    monkeypatch.setattr(device, '_ssh', AsyncMock(side_effect=AssertionError('SSH forbidden')))
    yield device
    device._ssh.assert_not_called()


def test_rehearsal_bound_to_parent_and_generation(env, folders, device):
    post, grant = env.client.post, admin(env)[1]
    assert not device.allow_reboot and asyncio.run(device.reboot()) == 'disabled'
    assert post(URL + '/prepare', headers=grant, json={}).status_code == 409
    with armed(folders) as proc:
        status = asyncio.run(device.status())
        assert status['rehearsal_available'] and not status['reboot_requires_confirmation']
        assert post(LIVE + '/prepare', headers=grant, json={}).status_code == 403
        assert post(URL + '/prepare', json={}).status_code == 403
        assert post(URL + '/prepare', headers=grant, json={'target': 'other'}).status_code == 400
        prep = post(URL + '/prepare', headers=grant, json={})
        assert prep.headers['cache-control'] == 'no-store'
        data = {'ticket': prep.json()['ticket'], 'confirm': True}
        assert post(URL, headers=grant, json=data | {'command': 'other'}).status_code == 400
        assert post(URL, headers=grant, json=data | {'confirm': 1}).status_code == 409
        assert post(URL, headers=admin(env)[1], json=data).status_code == 409
        env.store.set_setting('privacy_lock:dad', '1')
        assert post(URL, headers=grant, json=data).status_code == 403
        assert post(URL + '/prepare', headers=grant, json={}).status_code == 403
        env.store.set_setting('privacy_lock:dad', '0')
        assert proc.poll() is None
        approve(folders.parent, prep.json()['reference'])
        assert post(URL, headers=grant, json=data).json() == {'result': 'simulated'}
        assert proc.wait(3) == 0
        assert post(URL, headers=grant, json=data).status_code == 409
        assert env.store.get_setting('router_reboot_until', '0') == '0'


def test_stale_receipt_replaced_executor_and_grant_revocation(env, device, folders):
    post, grant = env.client.post, admin(env)[1]
    with armed(folders) as proc:
        prep = post(URL + '/prepare', headers=grant, json={}).json()
        data = {'ticket': prep['ticket'], 'confirm': True}
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
            peer.connect(str(next(folders.iterdir())))
        assert proc.wait(3) != 0
    with armed(folders) as proc:
        assert post(URL, headers=grant, json=data).status_code == 409
        data['ticket'] = post(URL + '/prepare', headers=grant, json={}).json()['ticket']
        router_receipt.write(device._receipt, {})
        assert post(URL, headers=grant, json=data).status_code == 409
        assert not asyncio.run(device.status())['rehearsal_available']
        env.rt.revoke_advanced_token(grant['X-Advanced-Token'])
        assert post(URL, headers=grant, json=data).status_code == 403
        assert proc.poll() is None


def test_simultaneous_launch_and_lost_ack(folders, monkeypatch):
    from server import router_executor as client
    monkeypatch.setattr(client, 'require_mount', lambda view: None)
    with armed(folders) as proc:
        def relaunch():
            return subprocess.run(proc.args, timeout=3, capture_output=True, env={'PATH': '/usr/bin:/bin'})
        assert relaunch().returncode != 0
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
            path = client.endpoint(folders)
            assert client.propose(path, REQUEST)
            approve(folders.parent, client.reference(client.generation(path), REQUEST))
            peer.connect(str(path))
            peer.send(client.frame(path, 'simulate', REQUEST))
        proc.wait(3)
        assert relaunch().returncode != 0


def test_no_retry_after_uncertain_ack(env, device, folders, monkeypatch):
    from server import router_executor as client
    calls = []

    def lost_ack(endpoint, request):
        assert int(env.store.get_setting('router_rehearsal_until', '0')) > 0
        calls.append(endpoint)
        return 'unknown'

    monkeypatch.setattr(client, 'submit', lost_ack)
    post, grant = env.client.post, admin(env)[1]
    with armed(folders):
        data = {'ticket': post(URL + '/prepare', headers=grant, json={}).json()['ticket'], 'confirm': True}
        assert post(URL, headers=grant, json=data).json() == {'result': 'unknown'}
        assert post(URL, headers=grant, json=data).status_code == 409
        assert post(URL + '/prepare', headers=grant, json={}).status_code == 409
    assert len(calls) == 1


def test_live_route_checks_lock_at_both_steps(env, monkeypatch):
    device = InternetRouter('test.invalid', allow_reboot=True)
    monkeypatch.setattr(device, '_ssh', AsyncMock(side_effect=AssertionError('SSH forbidden')))
    monkeypatch.setattr(env.rt.home_gateway, 'internet_router', device)
    post, grant = env.client.post, admin(env)[1]
    data = {'ticket': post(LIVE + '/prepare', headers=grant, json={}).json()['ticket'], 'confirm': True}
    assert post(LIVE, headers=grant, json=data | {'target': 'other'}).status_code == 400
    env.store.set_setting('privacy_lock:dad', '1')
    assert post(LIVE, headers=grant, json=data).status_code == 403
    assert post(LIVE + '/prepare', headers=grant, json={}).status_code == 403
    device._ssh.assert_not_called()


def test_expiry_consumption_and_wrong_operation(monkeypatch):
    from fastapi import HTTPException
    from server import parent_operations
    clock = [100.0]
    monkeypatch.setattr(parent_operations, '_confirmation_time', lambda: clock[0])
    tickets = parent_operations.Confirmations()
    action = ('rehearsal', 'generation')
    data = {'ticket': tickets.prepare('grant', action)['ticket'], 'confirm': True}
    with pytest.raises(HTTPException):
        tickets.consume('grant', ('reboot', 'generation'), data)
    clock[0] += 45
    with pytest.raises(HTTPException):
        tickets.consume('grant', action, data)
    data['ticket'] = tickets.prepare('grant', action)['ticket']
    tickets.consume('grant', action, data)
    with pytest.raises(HTTPException):
        tickets.consume('grant', action, data)


def test_absent_independent_consent_is_not_success(env, device, folders):
    post, grant = env.client.post, admin(env)[1]
    with armed(folders) as proc:
        prep = post(URL + '/prepare', headers=grant, json={}).json()
        assert len(prep['reference']) == 12
        data = {'ticket': prep['ticket'], 'confirm': True}
        assert post(URL, headers=grant, json=data).json() == {'result': 'rejected'}
        assert proc.wait(3) != 0
        assert post(URL, headers=grant, json=data).status_code == 409


def test_recheck_after_waiting_for_proposal(env, device, folders, monkeypatch):
    from server import router_executor as client
    original = client.propose

    def lock_during_proposal(path, request):
        assert original(path, request)
        env.store.set_setting('privacy_lock:dad', '1')
        return True

    monkeypatch.setattr(client, 'propose', lock_during_proposal)
    with armed(folders):
        reply = env.client.post(URL + '/prepare', headers=admin(env)[1], json={})
        assert reply.status_code == 403 and 'ticket' not in reply.json()
