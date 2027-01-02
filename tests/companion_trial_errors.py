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
    from trial import show, load_issue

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
        if mode in ('T1', 'T2'):
            # A one-use self-signed fixture in the private temporary test directory.
            san = 'IP:127.0.0.1' if mode == 'T1' else 'DNS:fixture.invalid'
            subprocess.run(['/usr/bin/openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256',
                            '-nodes', '-days', '1', '-subj', '/CN=fixture.invalid', '-addext', 'subjectAltName=' + san,
                            '-keyout', 'fixture.key', '-out', 'fixture.crt'], check=True, cwd=tmp, stderr=subprocess.DEVNULL)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(tmp/'fixture.crt', tmp/'fixture.key')
            listener.socket = ctx.wrap_socket(listener.socket, server_side=True)
        threading.Thread(target=listener.serve_forever, daemon=True).start()
    for code, err in [('T5', Gio.TlsError.CERTIFICATE_REQUIRED), ('T6', Gio.TlsError.HANDSHAKE)]:
        assert load_issue(GLib.Error.new_literal(Gio.tls_error_quark(), 'PRIVATE', err), Gio) == code
    assert load_issue(GLib.Error.new_literal(Gio.io_error_quark(), 'PRIVATE', Gio.IOErrorEnum.HOST_NOT_FOUND), Gio) == 'N2'
    assert load_issue(GLib.Error.new_literal(Gio.io_error_quark(), 'PRIVATE', Gio.IOErrorEnum.TIMED_OUT), Gio) == 'N3'
    scheme = 'https' if mode in ('T1', 'T2') else 'http'
    window, web = show(f'{scheme}://127.0.0.1:{port}', str(tmp/'filters'))
    Gtk.Widget.set_opacity(window, 0)
    window.set_accept_focus(False)
    banner = window.get_child().get_children()[0]
    deadline = time.monotonic() + 8
    while not banner.get_text().startswith('【') and time.monotonic() < deadline:
        Gtk.main_iteration_do(False)
        time.sleep(.005)
    first = banner.get_text()
    loop = GLib.MainLoop()
    GLib.timeout_add(350, loop.quit)
    loop.run()  # FINISHED after failure must not replace the specific reason.
    assert not web.get_visible() and first == banner.get_text()
    assert first.startswith('【' + mode), (mode, first[:3])
    assert not any(word in first for word in ('127.0.', 'PRIVATE', 'fixture', '://'))
    if mode in ('H1', 'H3'):
        assert ('HTTP 403' if mode == 'H1' else 'HTTP 503') in first
    print('PASS', mode)


if __name__ == '__main__':
    modes = ('T1', 'T2', 'H1', 'H3', 'P1', 'P2', 'H2', 'N1')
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
                               env=dict(env, HOME=tmp, PATH='/usr/bin:/bin'), timeout=18)
