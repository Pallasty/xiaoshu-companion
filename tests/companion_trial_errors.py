"""Exercise a packed GTK trial against synthetic loopback responses only. No real profile or trust changes."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time


def run(package, mode, tmp):
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import GLib, Gtk, Gio
    sys.path.insert(0, str(package))
    import trial
    from trial import show, load_issue, address_dialog, address

    local = mode.startswith('pin-')
    manual = mode == 'manual-pin'
    tls = local or manual or mode in ('T1', 'T2')
    if mode in ('T1', 'T2'):
        dialog, entry = address_dialog(Gtk)
        Gtk.Widget.set_opacity(dialog, 0)
        dialog.set_accept_focus(False)
        dialog.show_all()
        entry.set_text('https://fixture.invalid')
        def submit():
            if mode == 'T1':
                entry.emit('activate')
            else:
                dialog.get_widget_for_response(Gtk.ResponseType.OK).clicked()
            return GLib.SOURCE_REMOVE
        GLib.idle_add(submit)
        assert dialog.run() == Gtk.ResponseType.OK and address(entry.get_text()) == 'https://fixture.invalid'
        dialog.destroy()
    requests = []

    if mode == 'N1':
        # Held, but deliberately not listening. No other local service can use this port.
        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    else:
        class Page(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                requests.append(self.path)
                if mode == 'N3':
                    time.sleep(25)
                    return
                html = b'<html><body>PRIVATE</body></html>'
                if mode == 'P2':
                    html = (b'<script src="/static/home-operations.js?v=1"></script>' if self.path == '/'
                            else b'window.setupHomeOperations=function different(){}')
                self.send_response({'H1':403, 'H3':503, 'H2':302}.get(mode, 200))
                if mode == 'H2':
                    self.send_header('Location', '/other')
                self.send_header('Content-Type', 'text/html' if self.path == '/' else 'text/javascript')
                self.end_headers()
                self.wfile.write(html)

        listener = ThreadingHTTPServer(('127.0.0.1', 0), Page)
        port = listener.server_port
        if tls:
            # A one-use self-signed fixture in the private temporary test directory.
            san = 'DNS:fixture.invalid' if mode in ('T2', 'pin-name') else 'IP:127.0.0.1'
            dates = (['-not_before', '20000101000000Z', '-not_after', '20000102000000Z']
                     if mode == 'pin-expired' else ['-days', '1'])
            subprocess.run(['/usr/bin/openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256',
                            '-nodes', *dates, '-subj', '/CN=fixture.invalid', '-addext', 'subjectAltName=' + san,
                            '-keyout', 'fixture.key', '-out', 'fixture.crt'], check=True, cwd=tmp, stderr=subprocess.DEVNULL)
            if local or manual:
                # The sidecar is always in the isolated test home, never beside a real user's package.
                sys.argv[0] = str(tmp/'demo.pyz')
                trial.LOCAL_PORT = port
                pin = Path(trial.local_file())
                pin.write_bytes((tmp/'fixture.crt').read_bytes())
                pin.chmod(0o600)
                if mode == 'pin-replaced':
                    subprocess.run(['/usr/bin/openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt',
                                    'ec_paramgen_curve:P-256', '-nodes', '-days', '1', '-subj', '/CN=fixture.invalid',
                                    '-addext', 'subjectAltName=' + san, '-keyout', 'other.key', '-out', 'demo.pyz.local.crt'],
                                   check=True, cwd=tmp, stderr=subprocess.DEVNULL)
                assert trial.public_pin(pin) == pin.read_text()
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(tmp/'fixture.crt', tmp/'fixture.key')
            listener.socket = ctx.wrap_socket(listener.socket, server_side=True)
        threading.Thread(target=listener.serve_forever, daemon=True).start()
    for code, err in [('T5', Gio.TlsError.CERTIFICATE_REQUIRED), ('T6', Gio.TlsError.HANDSHAKE)]:
        assert load_issue(GLib.Error.new_literal(Gio.tls_error_quark(), 'PRIVATE', err), Gio) == code
    assert load_issue(GLib.Error.new_literal(Gio.io_error_quark(), 'PRIVATE', Gio.IOErrorEnum.HOST_NOT_FOUND), Gio) == 'N2'
    assert load_issue(GLib.Error.new_literal(Gio.io_error_quark(), 'PRIVATE', Gio.IOErrorEnum.TIMED_OUT), Gio) == 'N3'
    scheme = 'https' if tls else 'http'
    started = time.monotonic()
    window, web = show(f'{scheme}://127.0.0.1:{port}', str(tmp/'filters'), local=local)
    Gtk.Widget.set_opacity(window, 0)
    window.set_accept_focus(False)
    header, overlay = window.get_child().get_children()
    panel = next(child for child in overlay.get_children() if child != web)
    spinner, title, banner, close = panel.get_children()
    assert not header.get_visible() and not web.get_sensitive()
    assert ('专用证书' if local else '地址已提交') in banner.get_text() and spinner.get_property('active')
    deadline = started + (21 if mode == 'N3' else 8)
    while not banner.get_text().startswith('【') and time.monotonic() < deadline:
        Gtk.main_iteration_do(False)
        time.sleep(.005)
    first = banner.get_text()
    loop = GLib.MainLoop()
    GLib.timeout_add(350, loop.quit)
    loop.run()  # FINISHED after failure must not replace the specific reason.
    assert not web.get_visible() and first == banner.get_text()
    assert panel.get_mapped() and banner.get_mapped() and banner.get_allocated_height() > 10
    assert not spinner.get_visible() and close.get_mapped() and close.get_label() == '关闭窗口'
    if mode == 'N3':
        assert 15 <= time.monotonic() - started < 21 and requests == ['/']
    if mode == 'T1':
        assert title.get_text() == '证书验证未通过' and '尚未进入家长登录' in first
        assert '无需反复' in first and not requests
    if tls:
        assert not requests
    expected = {'pin-replaced':'T7', 'pin-name':'T2', 'pin-expired':'T3', 'manual-pin':'T1'}.get(mode, mode)
    assert first.startswith('【' + expected), (mode, first[:3])
    assert not any(word in first for word in ('127.0.', 'PRIVATE', 'fixture', '://'))
    if mode in ('H1', 'H3'):
        assert ('HTTP 403' if mode == 'H1' else 'HTTP 503') in first
    close.clicked()
    assert not window.get_visible()
    print('PASS', mode)


if __name__ == '__main__':
    modes = ('pin-replaced', 'pin-name', 'pin-expired', 'manual-pin', 'T1', 'T2', 'H1', 'H3', 'P1', 'P2', 'H2', 'N1', 'N3')
    if not __debug__ or not sys.flags.isolated or os.geteuid() == 0:
        raise SystemExit('Use /usr/bin/python3 -IB with the test package')
    package = Path(sys.argv[1]).resolve(strict=True)
    if len(sys.argv) == 3 and sys.argv[2] in modes:
        run(package, sys.argv[2], Path.home())
    else:
        for mode in modes:
            with tempfile.TemporaryDirectory() as tmp:
                env = {k:os.environ[k] for k in ('DISPLAY', 'XAUTHORITY', 'WAYLAND_DISPLAY', 'XDG_RUNTIME_DIR',
                       'DBUS_SESSION_BUS_ADDRESS', 'LANG') if k in os.environ}
                subprocess.run(['/usr/bin/python3', '-IB', __file__, package, mode], check=True,
                               env=dict(env, HOME=tmp, PATH='/usr/bin:/bin'), timeout=27)
