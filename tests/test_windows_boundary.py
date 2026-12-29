"""Fail closed at application startup for the paired Windows consumer."""
import asyncio
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from server import app as api, node_directory as nodes


@pytest.fixture
def view(tmp_path, monkeypatch):
    folder = tmp_path / 'view'
    folder.mkdir(mode=0o700)
    receipt = folder / 'windows-node.json'
    receipt.write_text('{}')
    receipt.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_WINDOWS_NODE', str(receipt))
    monkeypatch.setenv('XIAOSHU_WINDOWS_BINDING', 'a'*32)
    monkeypatch.setenv('XIAOSHU_WINDOWS_PRIVATE_ROOT', str(tmp_path/'hidden'))
    monkeypatch.delenv('SSH_AUTH_SOCK', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path))
    return receipt


def test_unconfigured_does_not_require_a_mount(monkeypatch):
    monkeypatch.setenv('SSH_AUTH_SOCK','/fake')
    nodes.check_windows_boundary()


def test_writable_view_blocks_startup(view):
    async def start():
        async with api.lifespan(api.app):
            pytest.fail('unsafe deployment started')
    with pytest.raises(RuntimeError, match='windows_boundary'):
        asyncio.run(start())


@pytest.mark.parametrize('reason', ['agent', 'ssh', 'control', 'unexpected', 'partial', 'marker', 'symlink'])
def test_reject_exposure(view, reason, monkeypatch):
    monkeypatch.setattr(os, 'statvfs', lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    if reason == 'agent':
        monkeypatch.setenv('SSH_AUTH_SOCK','/fake')
    elif reason == 'ssh':
        (Path.home()/'.ssh').mkdir()
    elif reason == 'control':
        Path(os.environ['XIAOSHU_WINDOWS_PRIVATE_ROOT']).mkdir()
    elif reason == 'unexpected':
        view.with_name('observer.key').touch()
    elif reason == 'partial':
        monkeypatch.delenv('XIAOSHU_WINDOWS_BINDING')
    elif reason == 'marker':
        monkeypatch.delenv('XIAOSHU_WINDOWS_PRIVATE_ROOT')
    else:
        view.symlink_to(view.rename(view.parent.parent/'copy'))
    with pytest.raises(RuntimeError, match='windows_boundary'):
        nodes.check_windows_boundary()


def test_router_needs_isolated_profile(view, monkeypatch):
    monkeypatch.setattr(os, 'statvfs', lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setenv('XIAOSHU_ROUTER_SSH', 'demo@192.168.2.1')
    with pytest.raises(RuntimeError, match='router_boundary'):
        nodes.check_windows_boundary()


def test_router_only_public_identity_and_socket(view, monkeypatch):
    import socket
    from server.internet_router import isolated_options
    root = view.parent.parent / 'router'
    root.mkdir(mode=0o700)
    monkeypatch.setenv('XIAOSHU_ROUTER_SSH', 'demo@192.168.2.1')
    monkeypatch.setenv('XIAOSHU_ROUTER_VIEW', str(root))
    monkeypatch.setattr(os, 'statvfs', lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    pub = root / 'router.pub'
    fixture = root.parent / 'synthetic'
    subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(fixture)], check=True)
    pub.write_bytes(fixture.with_suffix('.pub').read_bytes())
    known = root / 'known_hosts'
    known.write_text('192.168.2.1 ' + pub.read_text())
    for file in (pub, known):
        file.chmod(0o600)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(root / 'agent.sock'))
        (root / 'agent.sock').chmod(0o600)
        opts = isolated_options()
        from server.internet_router import InternetRouter
        assert InternetRouter.configured_host()._options == opts
        assert opts[:2] == ['-F','/dev/null']
        assert '-oIdentitiesOnly=yes' in opts and str(pub) in opts
        assert '-oIdentityAgent=' + str(root / 'agent.sock') in opts
        assert '-oUserKnownHostsFile=' + str(known) in opts
        nodes.check_windows_boundary()
        pub.write_text('PRIVATE-KEY-MUST-NOT-BE-USED')
        with pytest.raises(RuntimeError, match='router_boundary'):
            nodes.check_windows_boundary()
