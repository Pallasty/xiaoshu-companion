"""Static checks on pinned public Git objects; no running service or runtime data."""
import hashlib
import pytest
from scripts import verify_companion_candidate as c


def test_repeatable_six_files():
    one = c.candidate()
    assert one == c.candidate()
    assert set(one) == {'server/app.py', 'server/task_focus.py', 'server/compute_center.py',
                        'server/task_results.py', 'web/app.js', 'web/styles.css'}
    assert {p:hashlib.sha256(content).hexdigest() for p, content in one.items()} == c.EXPECTED
    for path, content in one.items():
        if path.endswith('.py'):
            compile(content, path, 'exec')
        assert b'<<<<<<<' not in content and b'DemoFocus' not in content
    original = c.blob(c.BASE, 'server/app.py')
    route = lambda b: b[b.index(b'@app.get("/api/parent/node_tasks")'):b.index(b'@app.get("/api/household/history")')]
    assert route(one['server/app.py']) == route(original)
    assert b'member_call' not in one['server/app.py'] + one['server/compute_center.py']
    assert b'clearNodeTasks' not in one['web/app.js']
    assert b'_legacy_windows' in one['server/compute_center.py']
    assert b'recheck_windows' not in one['server/compute_center.py']
    assert b'await asyncio.to_thread(fh.session_info, ref.sid)' in one['server/app.py']
    assert b'compute_status' in one['web/app.js']


def test_reject_source_drift(monkeypatch):
    read = c.blob
    def drift(ref, path):
        data = read(ref, path)
        return data + b'\n# drift\n' if ref == c.DONOR and path == 'server/task_results.py' else data
    monkeypatch.setattr(c, 'blob', drift)
    with pytest.raises(ValueError):
        c.candidate()


def test_overlay_is_code_only_and_pinned(tmp_path, monkeypatch):
    import json
    files = c.candidate()
    monkeypatch.setattr(c.tempfile, 'mkdtemp', lambda **kwargs: str(tmp_path))
    out = c.export(files)
    assert c.manifest(out / 'overlay') == c.EXPECTED
    assert {x.name for x in out.iterdir()} == {'overlay','manifest.json'}
    record = json.loads((out / 'manifest.json').read_text())
    assert record['sha256'] == c.EXPECTED and record['base'] == c.BASE and record['production'] == 'HOLD'
    script = (out / 'overlay/web/app.js').read_text()
    assert 'if (!nativeDialogs)' in script and 'idDialog.close?.()' in script
    assert 'if (!requireDialog()) return;' in script
    assert 'nativeDialogs && msg.memory_draft' in script


def test_closed_pair_preserves_the_rest():
    upgrade, fallback = c.closed_pair()
    assert set(upgrade) == set(c.EXPECTED)
    assert set(fallback) == {'server/app.py', 'web/app.js'}
    for tree in (upgrade, fallback):
        assert b'query_node_tasks' not in tree['server/app.py']
        assert b'aggregate_retired' in tree['server/app.py']
        assert b'/api/parent/node_tasks' not in tree['web/app.js']
        assert b'refreshNodeTasks(' not in tree['web/app.js']
        assert b'allow_node_tasks' in tree['web/app.js']
        assert b'freehand_sessions' in tree['server/app.py']
    for path, content in c.candidate().items():
        if path not in fallback:
            assert upgrade[path] == content
