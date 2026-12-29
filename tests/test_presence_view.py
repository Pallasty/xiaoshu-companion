import json
import os
import sqlite3
from types import SimpleNamespace

import pytest
from server import node_directory as nodes


def mapping(root, node):
    registry = root / 'profiles.json'
    registry.write_text(json.dumps({'windows': {'ab_node': node}}))
    registry.chmod(0o600)
    return registry


def test_paired_reader_forbids_raw_database(monkeypatch):
    monkeypatch.setenv('XIAOSHU_WINDOWS_BINDING', '1' * 32)
    monkeypatch.setenv('XIAOSHU_PRESENCE_DB', '/private/full.db')
    with pytest.raises(RuntimeError, match='presence_boundary'):
        nodes.check_windows_boundary()


@pytest.fixture
def projection(tmp_path, monkeypatch):
    from server import presence_view as view
    root = tmp_path / 'private'
    folder = root / 'view'
    root.mkdir(mode=0o700)
    folder.mkdir(mode=0o700)
    db = tmp_path / 'source.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE agent_presence(node, session, last_heartbeat_at)')
        conn.executemany('INSERT INTO agent_presence VALUES(?,?,?)',
                         [('demo', 'secret', 975), ('DEMO', 'hidden', 998), ('demo-extra', 'other', 999)])
    monkeypatch.setenv('XIAOSHU_PRESENCE_VIEW', str(folder))
    monkeypatch.setattr(view, 'now_ns', lambda: 100_000_000_000)
    monkeypatch.setattr(view, 'wall', lambda: 1000)
    view.publish(root, db, mapping(root, 'demo'))
    return view, root, db, folder / 'presence.json'


def readonly(monkeypatch):
    monkeypatch.setattr(os, 'statvfs', lambda path: SimpleNamespace(f_flag=os.ST_RDONLY))


def test_only_exact_label_and_bounded_age(projection, monkeypatch):
    view, root, db, path = projection
    assert not any(word in path.read_text() for word in ('secret', 'hidden', 'other', 'DEMO'))
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(RuntimeError, match='presence_boundary'):
        nodes.check_windows_boundary()
    readonly(monkeypatch)
    nodes.check_windows_boundary()
    assert '25 秒前' in nodes._presence('demo', now=1000)
    assert '不可用' in nodes._presence('other', now=1000)
    assert '有效' in nodes._presence('demo', now=1035)
    assert '过期' in nodes._presence('demo', now=1036)
    monkeypatch.setattr(view, 'now_ns', lambda: 136_000_000_000)
    assert '有效' not in nodes._presence('demo', now=1000)
    monkeypatch.setenv('XIAOSHU_PRESENCE_DB', str(db))
    with pytest.raises(RuntimeError, match='presence_boundary'):
        nodes.check_windows_boundary()
    assert '不可用' in nodes._presence('demo', now=1000)


@pytest.mark.parametrize('patch', [{'boot_id': 'old'}, {'extra': 'private'}, {'heartbeat': True},
                                   {'received_ns': 100_000_000_001}, {'heartbeat': 1001}])
def test_invalid_or_expired_projection(projection, patch, monkeypatch):
    _, _, _, path = projection
    path.write_text(json.dumps(json.loads(path.read_text()) | patch))
    readonly(monkeypatch)
    assert '有效' not in nodes._presence('demo', now=1000)


def test_loss_drops_success_without_creating_database(projection, monkeypatch):
    view, root, db, path = projection
    view.publish(root, db, mapping(root, 'missing'))
    readonly(monkeypatch)
    assert '无匹配' in nodes._presence('missing', now=1000)
    view.publish(root, db, mapping(root, 'demo'))
    db.unlink()
    with pytest.raises((OSError, sqlite3.Error)):
        view.publish(root, db, mapping(root, 'demo'))
    assert not db.exists() and json.loads(path.read_text()) == {}
    assert '不可用' in nodes._presence('demo', now=1000)


def test_invalid_mapping_clears_existing_projection(projection):
    view, root, db, path = projection
    registry = root / 'profiles.json'
    registry.write_text('{"windows":{"host":"demo"}}')
    registry.chmod(0o600)
    with pytest.raises(ValueError):
        view.publish(root, db, registry)
    assert json.loads(path.read_text()) == {}
