"""Synthetic widget driver. Mounted only in a headless desktop with no real sources."""
import json
import os
from pathlib import Path
import socket
import sys
import time

from desktop_companion import Assistant, Choice, DesktopWindow, pipe_control

assert os.environ['WLR_BACKENDS'] == 'headless' and os.environ['HOME'] == '/tmp'
assert {x for _, x in socket.if_nameindex()} == {'lo'}
assert not any(Path(x).exists() for x in ('/source', '/home', '/run/user', '/fixture'))


def exchange(data):
    print(json.dumps(data), flush=True)
    return input()


reference = input()
codex = reference.startswith('codex-')
work = reference.startswith('work-')
paired = work or codex or reference == 'PAIR'
handoff = '--handoff' in sys.argv
chosen = Choice('家庭工作进度演示','/demo','20261227-111111-abcdef')
if codex:
    chosen = Choice('Codex · 家庭工作演示', '/demo', reference)
if work:
    chosen = Choice('小舒研发 · 进度联测', '/demo', reference)
choices = (chosen,) if paired else (Choice('另一项工作','/demo','20261227-130000-bbbbbb'), chosen)
a = Assistant(pipe_control(0, 1), 'dad', None if paired else reference, choices, current=handoff)
w = DesktopWindow(a)
steps = []
elapsed = '--elapsed' in sys.argv


def drive():
    if not w.window.get_mapped():
        return True
    if a.state == 'link':
        assert a.reference is None and a.selected is None and not w.begin.get_sensitive()
        if not hasattr(w, 'requested'):
            assert exchange({'test':'link'}) == 'ok'
            w.requested = True
        if w.dialog and w.dialog.get_mapped():
            code = w.dialog.get_property('text').split('：')[-1].replace(' ', '')
            assert w.dialog.get_default_widget() == w.dialog.get_widget_for_response(w.Gtk.ResponseType.CANCEL)
            assert exchange({'test':'match','digits':code}) == 'match'
            w.dialog.get_widget_for_response(w.Gtk.ResponseType.OK).clicked()
            assert a.state == 'choose' and not a.selected
        return True
    if handoff and not hasattr(w, 'listening'):
        assert not w.begin.get_sensitive() and w.pick.get_active() == -1
        assert exchange({'test':'listening'}) == 'ok'
        w.listening = True
    if not steps:
        if handoff:
            if not a.proposal:
                return True
            assert w.pick.get_active() == (0 if paired else 1) and not w.pick.get_sensitive()
            assert w.begin.get_sensitive() and a.selected is None
        else:
            assert not w.begin.get_sensitive() and w.pick.get_active() == -1
            w.pick.set_active(0 if paired else 1)
        w.begin.clicked()
        assert a.state == 'ready'
        steps.append('selected')
        assert exchange({'test':'selected'}) == 'ok'
    elif a.state == 'pending' and w.dialog.get_mapped():
        code = w.dialog.get_property('text').split('：')[-1].replace(' ', '')
        assert w.dialog.get_default_widget() == w.dialog.get_widget_for_response(w.Gtk.ResponseType.CANCEL)
        # Only the isolated test checks the synthetic phone code. No auto-accept in GTK itself.
        if exchange({'test':'verify','digits':code}) != 'match':
            w.dialog.get_widget_for_response(w.Gtk.ResponseType.CANCEL).clicked()
            raise AssertionError('unmatched phone')
        w.dialog.get_widget_for_response(w.Gtk.ResponseType.OK).clicked()
        assert a.state == 'active'
        steps.append('confirmed')
        assert exchange({'test':'confirmed'}) == 'ok'
        w.started = time.monotonic()
    elif elapsed and a.state == 'active' and time.monotonic() - w.started >= 130.2:
        assert exchange({'test':'later'}) == 'stop'
        w.stop.clicked()
        assert a.state == 'ended'
        assert exchange({'test':'stopped'}) == 'ok'
    elif a.state == 'ended':
        assert steps == ['selected','confirmed'] and w.dialog is None
        assert not w.stop.get_sensitive()
        steps.append('ended')
        w.window.close()
        return False
    return True


w.GLib.timeout_add(100, drive)
w.GLib.timeout_add_seconds(167 if elapsed else 35, w.Gtk.main_quit)
w.Gtk.main()
assert steps == ['selected', 'confirmed', 'ended']
print(json.dumps({'test':'done'}),flush=True)
