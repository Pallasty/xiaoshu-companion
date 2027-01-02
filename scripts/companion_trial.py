"""Foreground Linux trial. No installation, production discovery or persistent browser profile."""
import json
import os
import pkgutil
import re
import sys
import tempfile
from urllib.parse import urlsplit


def address(value):
    """Only an explicit HTTPS home page. No URL parameters, credentials or discovery."""
    if not re.fullmatch(r'https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?/?', value):
        raise ValueError
    u = urlsplit(value)
    if u.port == 0 or any(not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label)
                          for label in u.hostname.split('.')):
        raise ValueError
    return 'https://' + u.hostname + (f':{u.port}' if u.port not in (None, 443) else '')


def overlay(origin):
    template = pkgutil.get_data('trial', 'companion_trial.js.in').decode()
    return template.replace('/*ORIGIN*/', json.dumps(origin))


def rules(origin):
    # WebKit content filters: no lists, history, other admin endpoints, external assets or setup.
    prefix = '^' + origin.replace('.', r'\.')
    paths = ['/$', '/static/[a-zA-Z0-9._/-]+.*$', '/api/parent/advanced/status[?]member_id=[a-zA-Z0-9_%-]+$',
             '/api/parent/advanced/unlock$', '/api/parent/advanced/lock$', '/api/parent/freehand/focus$']
    allow = [prefix + path for path in paths] + [prefix.replace('http', 'ws', 1) + '/ws/companion$']
    return json.dumps([{'trigger':{'url-filter':'.*'}, 'action':{'type':'block'}}] + [
        {'trigger':{'url-filter':url}, 'action':{'type':'ignore-previous-rules'}} for url in allow]).encode()


def show(origin, tmp):
    import gi
    gi.require_version('Gtk', '3.0')
    gi.require_version('WebKit2', '4.1')
    from gi.repository import GLib, Gtk, WebKit2 as W
    ctx = W.WebContext.new_ephemeral()
    ctx.set_tls_errors_policy(W.TLSErrorsPolicy.FAIL)
    ctx.set_sandbox_enabled(True)
    if not ctx.get_sandbox_enabled():
        raise RuntimeError('WebKit sandbox required')
    view = W.WebView.new_with_context(ctx)
    content = view.get_user_content_manager()
    content.add_script(W.UserScript.new(overlay(origin), W.UserContentInjectedFrames.TOP_FRAME,
                                       W.UserScriptInjectionTime.START, None, None))
    def deny(_, request):
        request.deny()
        return True
    view.connect('permission-request', deny)
    ctx.connect('download-started', lambda _, download: download.cancel())
    window = Gtk.Window(title='小舒 · 电脑单项关注（临时）')
    window.set_default_size(680, 610)
    column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    banner = Gtk.Label(label='正在核对小舒页面…')
    banner.set_line_wrap(True)
    column.pack_start(banner, False, False, 8)
    column.pack_start(view, True, True, 0)
    window.add(column)
    window.connect('destroy', lambda *_: Gtk.main_quit())
    # Keep the renderer mapped during startup. An unmapped WebView may defer page events.
    view.set_sensitive(False)
    view.set_opacity(0)
    window.show_all()

    def failed(*_):
        view.hide()
        banner.set_text('无法打开匹配的页面。请核对小舒首页、受信证书和版本。没有更改服务。')
        return True

    def navigation(_, decision, kind):
        if kind == W.PolicyDecisionType.RESPONSE:
            return False
        if (kind == W.PolicyDecisionType.NAVIGATION_ACTION and
                decision.get_navigation_action().get_request().get_uri() == origin + '/'):
            return False
        decision.ignore()
        return True

    def loaded(_, event):
        if event == W.LoadEvent.STARTED:
            view.set_sensitive(False)
            view.set_opacity(0)
        if event != W.LoadEvent.FINISHED or view.get_uri() != origin + '/':
            return
        def checked(web, result):
            try:
                if web.evaluate_javascript_finish(result).to_boolean():
                    banner.set_text(origin + '   ·   仅本窗口。关窗不取消已建立的关注。')
                    web.set_opacity(1)
                    web.set_sensitive(True)
                    return
            except GLib.Error:
                pass
            failed()
        view.evaluate_javascript("!!document.querySelector('#xsTrial #singleWork')", -1, None, None, None, checked)

    view.connect('decide-policy', navigation)
    view.connect('load-changed', loaded)
    view.connect('load-failed', failed)
    view.connect('load-failed-with-tls-errors', failed)
    view.connect('web-process-terminated', failed)
    store = W.UserContentFilterStore.new(tmp)
    def compiled(obj, result):
        try:
            content.add_filter(obj.save_finish(result))
        except GLib.Error:
            return failed()
        view.load_uri(origin + '/')
    store.save('only-focus', GLib.Bytes.new(rules(origin)), None, compiled)
    return window, view


def main():
    if len(sys.argv) != 1 or os.geteuid() == 0 or not sys.flags.isolated:
        raise SystemExit('Use the packaged xiaoshu-focus.pyz')
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk
    dialog = Gtk.Dialog(title='小舒 · 打开临时关注窗口')
    dialog.add_buttons('取消', Gtk.ResponseType.CANCEL, '打开', Gtk.ResponseType.OK)
    box = dialog.get_content_area()
    box.set_border_width(20)
    box.set_spacing(12)
    box.add(Gtk.Label(label='只填你平时信任的小舒 HTTPS 首页，不填工作链接、编号或密码。\n'
                            '打开后由小舒原页面解锁。旧版选定和查询会读取该项元数据（含标题）、运行锁与记录时间。\n'
                            '不会打开工作历史。关注最长 30 分钟，退出前请先取消关注并立即锁定。'))
    entry = Gtk.Entry()
    entry.set_placeholder_text('https://…')
    box.add(entry)
    dialog.show_all()
    while dialog.run() == Gtk.ResponseType.OK:
        try:
            origin = address(entry.get_text().strip())
        except ValueError:
            entry.set_text('')
            entry.set_placeholder_text('只接受 https://主机名 或 https://主机名:端口')
            continue
        dialog.destroy()
        with tempfile.TemporaryDirectory(prefix='xs-focus-') as tmp:
            window, view = show(origin, tmp)
            Gtk.main()
        return
    dialog.destroy()


if __name__ == '__main__':
    main()
