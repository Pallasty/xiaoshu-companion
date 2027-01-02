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


WAIT_MS = 15_000


# Fixed messages only. Never show a native error string, headers, URL or page content on failure.
ISSUES = {
    'N1': '未能加载首页。请核对电脑能否访问同一个 HTTPS 首页和端口。',
    'N2': '这台电脑未能解析主机名。请核对首页中的主机名。',
    'N3': '等待首页超时，已停止加载。没有自动重试。',
    'T1': '这台电脑的临时窗口不信任首页证书的签发方，已停止加载。尚未进入家长登录。\n\niPhone 能打开首页，不代表这里也已信任。无需反复输入地址或更改任务权限。请勿跳过证书验证。',
    'T2': '证书与首页主机名不匹配。请核对原首页，不要换用其他地址绕过验证。',
    'T3': '证书不在有效期内。请核对电脑时间。',
    'T4': '首页证书未通过验证，已停止。请勿跳过验证。',
    'T5': '此入口要求客户端证书。临时窗口没有完成该验证。',
    'T6': '未能建立 HTTPS 连接。请核对是否为原 HTTPS 入口和端口。',
    'H1': '入口拒绝访问。这不是小舒的家长权限提示。',
    'H2': '页面要跳到其他位置，临时窗口没有继续。请使用原小舒首页。',
    'H3': '入口未返回可用的首页。请核对小舒首页和端口。',
    'P1': '页面已返回，未检测到预期的小舒脚本。请核对是否为小舒首页。',
    'P2': '小舒任务脚本与试用包版本不匹配。未启用单项关注。',
    'P3': '任务脚本已匹配，但关注面板未能初始化。',
    'L1': '临时窗口的加载规则未能启用，没有打开首页。',
    'L2': '临时浏览器意外退出。请关闭窗口。',
    'L3': '临时窗口无法核对页面，未启用单项关注。',
}


def failure_text(code, status=0):
    if code not in ISSUES:
        code = 'L3'
    suffix = f' · HTTP {status}' if code in ('H1', 'H3') and 100 <= status <= 599 else ''
    return f'【{code}{suffix}】{ISSUES[code]}\n\n如需反馈，只说代码即可，不用发送地址或截图。'


def load_issue(error, gio):
    if error.matches(gio.tls_error_quark(), gio.TlsError.CERTIFICATE_REQUIRED):
        return 'T5'
    if error.matches(gio.tls_error_quark(), error.code):
        return 'T6'
    if error.matches(gio.io_error_quark(), gio.IOErrorEnum.TIMED_OUT):
        return 'N3'
    if (error.matches(gio.resolver_error_quark(), error.code) or
            error.matches(gio.io_error_quark(), gio.IOErrorEnum.HOST_NOT_FOUND)):
        return 'N2'
    return 'N1'


def show(origin, tmp):
    import gi
    gi.require_version('Gtk', '3.0')
    gi.require_version('WebKit2', '4.1')
    from gi.repository import Gio, GLib, Gtk, WebKit2 as W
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
    header = Gtk.Label()
    header.set_line_wrap(True)
    column.pack_start(header, False, False, 8)
    stack = Gtk.Overlay()
    stack.add(view)
    column.pack_start(stack, True, True, 0)
    window.add(column)

    # A separate native panel remains visible even when WebKit cannot draw a page.
    panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
    panel.set_valign(Gtk.Align.CENTER)
    panel.set_halign(Gtk.Align.CENTER)
    panel.set_margin_start(24)
    panel.set_margin_end(24)
    spinner = Gtk.Spinner()
    spinner.set_size_request(32, 32)
    spinner.set_halign(Gtk.Align.CENTER)
    title = Gtk.Label()
    banner = Gtk.Label()
    banner.set_max_width_chars(44)
    banner.set_line_wrap(True)
    banner.set_justify(Gtk.Justification.CENTER)
    close = Gtk.Button.new_with_label('取消并关闭')
    close.set_halign(Gtk.Align.CENTER)
    close.connect('clicked', lambda *_: window.destroy())
    for widget in (spinner, title, banner, close):
        panel.add(widget)
    stack.add_overlay(panel)
    # Leave the renderer mapped while waiting: WebKit can defer events if unmapped.
    view.set_sensitive(False)
    view.set_opacity(0)
    window.show_all()
    header.hide()

    # FINISHED can follow a load failure. Late signals must not replace a specific
    # error, show an old document or start navigation after timeout/close.
    failed = False
    generation = 0
    timer = None

    def stop_wait():
        nonlocal timer
        if timer is not None:
            GLib.source_remove(timer)
            timer = None
        spinner.stop()
        spinner.hide()

    def destroyed(*_):
        nonlocal failed
        failed = True
        stop_wait()
        if Gtk.main_level():
            Gtk.main_quit()

    window.connect('destroy', destroyed)

    def fail(code, status=0):
        nonlocal failed
        if not failed:
            failed = True
            stop_wait()
            header.hide()
            view.set_sensitive(False)
            view.hide()
            title.set_markup('<span size="x-large" weight="bold">' + (
                '证书验证未通过' if code == 'T1' else '未能打开小舒首页') + '</span>')
            banner.set_text(failure_text(code, status))
            close.set_label('关闭窗口')
            panel.show()
        return True

    def timed_out():
        nonlocal timer
        timer = None
        fail('N3')
        view.stop_loading()
        return GLib.SOURCE_REMOVE

    def waiting(message):
        nonlocal timer
        if timer is None:
            timer = GLib.timeout_add(WAIT_MS, timed_out)
        header.hide()
        title.set_markup('<span size="x-large" weight="bold">正在打开小舒</span>')
        banner.set_text(message + '\n最多等待 15 秒，不会自动重试。')
        panel.show()
        spinner.show()
        spinner.start()

    waiting('地址已提交，正在准备临时窗口。')

    def tls_failed(_, uri, certificate, flags):
        f = Gio.TlsCertificateFlags
        if flags & f.BAD_IDENTITY:
            return fail('T2')
        if flags & (f.EXPIRED | f.NOT_ACTIVATED):
            return fail('T3')
        return fail('T1' if flags & f.UNKNOWN_CA else 'T4')

    def navigation(_, decision, kind):
        if failed:
            decision.ignore()
            return True
        if kind == W.PolicyDecisionType.RESPONSE:
            if not decision.is_main_frame_main_resource():
                return False
            response = decision.get_response()
            status = response.get_status_code()
            if response.get_uri() != origin + '/':
                fail('H2')
            elif status in (401, 403, 407):
                fail('H1', status)
            elif status != 200 or response.get_mime_type() != 'text/html':
                fail('H3', status)
            else:
                return False
        elif kind == W.PolicyDecisionType.NAVIGATION_ACTION:
            if decision.get_navigation_action().get_request().get_uri() == origin + '/':
                return False
            fail('H2')
        decision.ignore()
        return True

    def loaded(_, event):
        nonlocal generation
        if failed:
            return
        if event == W.LoadEvent.STARTED:
            generation += 1
            waiting('正在连接并验证首页。')
            view.set_sensitive(False)
            view.set_opacity(0)
        if event == W.LoadEvent.COMMITTED:
            waiting('已收到首页，正在核对任务面板。')
        if event != W.LoadEvent.FINISHED:
            return
        if view.get_uri() != origin + '/':
            fail('H2')
            return
        current = generation

        def checked(web, result):
            if failed or current != generation:
                return
            try:
                state = web.evaluate_javascript_finish(result).to_string()
            except GLib.Error:
                return fail('L3')
            if state != 'ready':
                return fail(state if state in ('P1', 'P2', 'P3') else 'L3')
            stop_wait()
            panel.hide()
            header.set_text(origin + '   ·   仅本窗口。关窗不取消已建立的关注。')
            header.show()
            web.set_opacity(1)
            web.set_sensitive(True)

        probe = """(() => {
          if (document.querySelector('#xsTrial #singleWork')) return 'ready';
          const stage = document.documentElement.dataset.xsTrialStage;
          return stage === 'P2' || stage === 'P3' ? stage : 'P1';
        })()"""
        view.evaluate_javascript(probe, -1, None, None, None, checked)

    view.connect('decide-policy', navigation)
    view.connect('load-changed', loaded)
    view.connect('load-failed', lambda _, stage, uri, error: fail(load_issue(error, Gio)))
    view.connect('load-failed-with-tls-errors', tls_failed)
    view.connect('web-process-terminated', lambda *_: fail('L2'))
    store = W.UserContentFilterStore.new(tmp)
    def compiled(obj, result):
        if failed:
            return
        try:
            content.add_filter(obj.save_finish(result))
        except GLib.Error:
            return fail('L1')
        view.load_uri(origin + '/')
    store.save('only-focus', GLib.Bytes.new(rules(origin)), None, compiled)
    return window, view


def address_dialog(Gtk):
    dialog = Gtk.Dialog(title='小舒 · 打开临时关注窗口')
    dialog.add_buttons('取消', Gtk.ResponseType.CANCEL, '打开', Gtk.ResponseType.OK)
    box = dialog.get_content_area()
    box.set_border_width(20)
    box.set_spacing(12)
    box.add(Gtk.Label(label='只填你平时信任的小舒 HTTPS 首页，不填工作链接、编号或密码。\n'
                            '打开后由小舒原页面解锁。旧版选定和查询会读取该项元数据（含标题）、运行锁与记录时间。\n'
                            '不会打开工作历史。关注最长 30 分钟，退出前请先取消关注并立即锁定。'))
    entry = Gtk.Entry()
    entry.set_placeholder_text('https://…　按回车或点击“打开”')
    box.add(entry)
    dialog.set_default_response(Gtk.ResponseType.OK)
    entry.set_activates_default(True)
    entry.grab_focus()
    return dialog, entry


def main():
    if len(sys.argv) != 1 or os.geteuid() == 0 or not sys.flags.isolated:
        raise SystemExit('Use the packaged xiaoshu-focus.pyz')
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk
    dialog, entry = address_dialog(Gtk)
    dialog.show_all()
    while dialog.run() == Gtk.ResponseType.OK:
        try:
            origin = address(entry.get_text().strip())
        except ValueError:
            entry.set_text('')
            entry.set_placeholder_text('【A1】请填 https://主机名 或 https://主机名:端口，不带路径和参数')
            continue
        dialog.destroy()
        with tempfile.TemporaryDirectory(prefix='xs-focus-') as tmp:
            window, view = show(origin, tmp)
            Gtk.main()
        return
    dialog.destroy()


if __name__ == '__main__':
    main()
