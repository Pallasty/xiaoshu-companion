from scripts import companion_integrated as ic


def test_both_trees_retain_b43a_and_use_only_views():
    pair = ic.build_pair()
    for files, pinned in zip(pair, ic.c.closed_pair(), strict=True):
        for path, content in pinned.items():
            if files is pair[0] and path in ('web/app.js','web/styles.css'):
                assert b'shareDesk' in files[path]
            elif files is pair[0] and path == 'server/task_focus.py':
                assert files[path] == (ic.c.ROOT/path).read_bytes()
                assert b'source_matches' in files[path] and b'task_focus.source_matches' in files['server/app.py']
            elif path not in ('server/app.py','server/compute_center.py'):
                assert files[path] == content
        for path, content in files.items():
            if path.endswith('.py'):
                compile(content, path, 'exec')
        app = files['server/app.py']
        assert b'aggregate_retired' in app and b'query_node_tasks' not in app
        assert b'FreehandSessions.configured()' not in app and b'TaskClient()' in app
        assert b'await member_call(RUNTIME, grant, fh.focus_info' in app
        assert b'XIAOSHU_PRESENCE_DB' not in files['server/node_directory.py']
        assert b'presence_view.read' in files['server/node_directory.py']
        assert b'/rehearsal' not in files['server/parent_operations.py']
    assert b'member_call(runtime, grant, fh.focus_info' in pair[0]['server/compute_center.py']
    assert 'server/compute_center.py' not in pair[1]
    assert b'register_share' in pair[0]['server/parent_operations.py']
    assert b'register_share' not in pair[1]['server/parent_operations.py']


def test_no_synthetic_routes_and_no_direct_reader():
    for files in ic.build_pair():
        ops = files['server/parent_operations.py']
        assert b'/freehand/binding' in ops and b'await member_call(runtime, grant, runtime.freehand_sessions.history' in ops
        assert b'/simulate' not in ops and b'/receipts/' not in ops
        assert b'self.rehearsal = False' in files['server/progress_client.py']
        assert b'presence_view.mounted()' in files['server/app.py']
        assert b'XIAOSHU_ROUTER_RECEIPT' in files['server/app.py']
