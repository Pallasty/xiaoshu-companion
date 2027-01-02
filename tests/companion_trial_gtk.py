"""GTK interaction on the synthetic loopback fixture only. No global keyboard or pointer events."""
from pathlib import Path
import re
import sys
import tempfile
import time

import gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, Gdk, GLib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, sys.argv[2])
import trial
from scripts.verify_task_boundary import SID


def run(tmp, origin):
    assert re.fullmatch('https?://127[.]0[.]0[.]1:[0-9]+', origin)
    local = origin.startswith('https:')
    if local:
        trial.LOCAL_PORT = int(origin.rsplit(':', 1)[1])
        assert trial.local_origin() == origin
        sys.argv[0] = sys.argv[2]
        dialog, entry = trial.address_dialog(Gtk)
        Gtk.Widget.set_opacity(dialog, 0)
        dialog.set_accept_focus(False)
        dialog.show_all()
        button, = [w for w in dialog.get_content_area().get_children()
                   if isinstance(w, Gtk.Button) and w.get_label() == '打开本机小舒']
        GLib.idle_add(button.clicked)
        assert dialog.run() == trial.LOCAL_RESPONSE and not entry.get_text()
        dialog.destroy()
    win, web = trial.show(origin, tmp, local=local)
    Gtk.Widget.set_opacity(win, 0)
    win.set_accept_focus(False)
    assert web.is_ephemeral()
    confirmations = []

    def confirm(_, dialog):
        confirmations.append(dialog.get_message().endswith(SID))
        dialog.confirm_set_confirmed(True)
        return True
    web.connect('script-dialog', confirm)

    def js(code):
        loop = GLib.MainLoop()
        result = []
        def done(view, reply):
            try:
                result.append(view.evaluate_javascript_finish(reply).to_string())
            finally:
                loop.quit()
        web.evaluate_javascript('(()=>{const el=id=>document.getElementById(id);'+code+'})()',
                                -1, None, None, None, done)
        loop.run()
        return result[0]

    def wait(expr):
        end = time.monotonic() + 8
        while time.monotonic() < end:
            loop = GLib.MainLoop()
            GLib.timeout_add(65, loop.quit)
            loop.run()
            # Do not evaluate in a document about to be replaced by the initial navigation.
            if web.get_sensitive() and js(f'return !!({expr})') == 'true':
                return
        panel = next(w for w in win.get_child().get_children()[1].get_children() if w != web)
        raise AssertionError((expr, panel.get_children()[2].get_text()[:4]))

    def press():
        js("document.querySelector('#singleWork button').focus()")
        for kind in (Gdk.EventType.KEY_PRESS, Gdk.EventType.KEY_RELEASE):
            ev = Gdk.Event.new(kind)
            ev.window = web.get_window()
            ev.keyval, ev.hardware_keycode = Gdk.KEY_Return, 36
            ev.set_device(web.get_display().get_default_seat().get_keyboard())
            web.event(ev)
    wait("el('singleWork') && el('memberSelect').options.length")
    assert web.get_visible() and web.get_sensitive()
    header, overlay = win.get_child().get_children()
    assert header.get_visible() and '关窗不取消' in header.get_text()
    if local:
        assert '证书已核对' in header.get_text() and origin not in header.get_text()
    assert not any(child.get_visible() for child in overlay.get_children() if child != web)
    assert js("return !el('fhOpen').offsetWidth && !el('refreshNodeTasksBtn').offsetWidth") == 'true'
    js("const m=el('memberSelect');m.value='dad';m.dispatchEvent(new Event('change'))")
    wait("el('advancedConfigToggleBtn').offsetWidth && !el('singleWork').offsetWidth")
    js("el('advancedConfigToggleBtn').click()")
    wait("el('advancedPasscodeInput').offsetWidth")
    js("el('advancedPasscodeInput').value='128456';el('advancedPasscodeForm').requestSubmit()")
    wait("el('singleWork').open && document.querySelector('#singleWork input').offsetWidth")
    js(f"document.querySelector('#singleWork input').value='{SID}';document.querySelector('#singleWork button').click()")
    assert not confirmations
    press()
    wait("el('singleWork').textContent.includes('已关注。')")
    assert confirmations == [True]
    print('selected', flush=True)
    assert input() == 'stop'
    press()
    wait("el('singleWork').textContent.includes('已取消这次关注')")
    assert confirmations == [True, True]
    js("el('advancedLockNowBtn').click()")
    wait("!el('singleWork').offsetWidth && !document.querySelector('#singleWork input').value")
    # Close the WebView while GTK can still dispatch its pending teardown events.
    # Do not leave a mapped renderer alive until interpreter shutdown.
    win.destroy()
    loop = GLib.MainLoop()
    GLib.timeout_add(400, loop.quit)
    loop.run()
    assert not win.get_visible()
    print('cancelled', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(tmp, sys.argv[1])
