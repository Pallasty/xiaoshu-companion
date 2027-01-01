"""Native, foreground supervisor for one trusted desktop binding. No discovery or HTTP."""
from dataclasses import dataclass
import json
import os
import selectors
import re
import time


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


@dataclass(frozen=True)
class Choice:
    # Provided by the independent supervisor, NOT by a browser or directory scan.
    label: str
    project: str
    sid: str


class Assistant:
    """Own the independent control channel while the local window is open."""
    def __init__(self, control, member, reference, choices, *, current=False):
        self.choices = tuple(choices)
        pairing = reference is None and len(self.choices) == 1 and (
            current or re.fullmatch('(?:codex|work)-[0-9a-f]{32}', self.choices[0].sid))
        if ((not pairing and not re.fullmatch('[a-f0-9]{64}', reference or '')) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', member)
                or not 1 <= len(self.choices) <= 32
                or len({c.label for c in self.choices}) != len(self.choices)
                or any(not c.label.strip() or len(c.label) > 80 or not c.label.isprintable() for c in self.choices)):
            raise ValueError('explicit trusted choices required')
        self.control, self.member, self.reference = control, member, reference
        self.current = current
        self.proposal = None
        self.listening = False
        self.state = 'link' if pairing else 'choose'
        self.registered = False
        self.selected = self.ticket = None
        self.review_until = self.pulse_at = 0
        self.last = clock()
        self.suspend_gap = self.last - time.monotonic()

    def _check(self):
        now = clock()
        if (self.state == 'ended' or not 0 <= now - self.last < 20
                or now - time.monotonic() - self.suspend_gap > .5):
            self.end()
            raise ValueError('control link expired')
        self.last = now
        if now >= self.pulse_at:
            if self.control({'op':'pulse'}) != 'alive':
                self.state = 'ended'
                raise ValueError('control unavailable')
            self.pulse_at = now + 5
        return now

    def choose(self, index):
        if self.state != 'choose' or type(index) is not int or not 0 <= index < len(self.choices):
            raise ValueError('select one task')
        self._check()
        c = self.choices[index]
        packet = dict(op='desktop_pick', member=self.member, reference=self.reference,
                      project=c.project, sid=c.sid)
        if self.current:
            if not self.proposal or self.proposal[0] != index:
                raise ValueError('confirm the linked task only')
            packet.update(op='pick_current', ticket=self.proposal[1])
            self.proposal = None
        if self.control(packet) != 'approved':
            raise ValueError('not approved')
        self.selected, self.state = c, 'ready'

    def tick(self):
        now = self._check()
        if self.state == 'link':
            if not self.registered:
                choice = self.choices[0]
                if self.control(dict(op='link_listen', member=self.member, project=choice.project,
                                     sid=choice.sid)) != 'listening':
                    raise ValueError('local link unavailable')
                self.registered = True
            status = json.loads(self.control({'op':'link_state'}))
            if status['state'] == 'waiting':
                return {'state':'link'}
            if (status['state'] != 'confirm' or not re.fullmatch('[0-9]{6}',status['digits'])
                    or not re.fullmatch('[0-9a-f]{64}',status['ticket'])):
                raise ValueError('no active link')
            if not self.ticket:
                self.ticket, self.review_until = status['ticket'], now + 15
            if status['ticket'] != self.ticket or now >= self.review_until:
                self.end()
                return {'state':'ended'}
            return dict(status, state='pending', linking=True)
        if self.state == 'choose':
            if not self.current:
                return {'state':'choose'}
            binding = dict(member=self.member, reference=self.reference)
            if not self.listening:
                if self.control(dict(binding, op='listen_current')) != 'listening':
                    raise ValueError('binding unavailable')
                self.listening = True
            hint = json.loads(self.control(dict(binding, op='get_current')))
            previous, self.proposal = self.proposal, None
            if not hint:
                return {'state':'choose', 'message':'交接已过期，请重新发起。' if previous else '请在关联的 Freehand 工作页点“交给小舒关注”。'}
            matches = [i for i,c in enumerate(self.choices) if c.sid == hint['sid']]
            if len(matches) != 1 or not re.fullmatch('[0-9a-f]{64}', hint['ticket']):
                return {'state':'choose', 'message':'无法唯一核对获准任务，未打开任何记录。'}
            self.proposal = (matches[0], hint['ticket'])
            return {'state':'choose', 'message':'请核对任务名称，确认后才会读取进度。'}
        status = json.loads(self.control(dict(op='desktop_state', reference=self.reference)))
        state = status['state']
        if state == 'pending':
            if (not re.fullmatch('[0-9]{6}', status['digits']) or not re.fullmatch('[a-f0-9]{64}', status['ticket'])):
                raise ValueError('invalid confirmation')
            if self.ticket != status['ticket']:
                self.ticket, self.review_until = status['ticket'], now + 15
            elif now >= self.review_until:
                self.decide(self.ticket, False)
                return {'state':'ended'}
        elif self.state in ('pending', 'active') and state != 'active':
            self.end()
            return {'state':'ended'}
        self.state = state
        return status

    def decide(self, ticket, allow):
        now = self._check()
        if self.state == 'link':
            if not ticket or ticket != self.ticket or allow is not True or now >= self.review_until:
                self.end()
                return
            key = self.control(dict(op='link_accept',ticket=ticket))
            if not re.fullmatch('[0-9a-f]{64}',key):
                raise ValueError('link not confirmed')
            self.reference, self.ticket, self.state = key, None, 'choose'
            return
        if self.state != 'pending' or ticket != self.ticket or not ticket:
            raise ValueError('no current request')
        accept = allow is True and now < self.review_until
        self.ticket = None
        result = self.control(dict(op='accept' if accept else 'decline', ticket=ticket))
        if accept and result == 'shared':
            self.state = 'active'
        else:
            self.end()

    def end(self):
        if self.state == 'link':
            self.ticket, self.state = None, 'ended'
            if self.control({'op':'link_end'}) != 'ended':
                raise ValueError('link not closed')
            return
        active = self.state != 'ended' and (self.registered or self.selected is not None or self.listening)
        self.state, self.ticket = 'ended', None
        if active and self.control(dict(op='revoke', reference=self.reference)) != 'revoked':
            raise ValueError('withdrawal unconfirmed')


class DesktopWindow:
    """GTK3 belongs to the local controller, never the web or session reader."""
    def __init__(self, assistant):
        import gi
        gi.require_version('Gtk', '3.0')
        from gi.repository import Gtk, GLib
        self.Gtk, self.GLib, self.assistant = Gtk, GLib, assistant
        self.dialog = None
        self.window = Gtk.Window(title='小舒 · 家庭工作伙伴')
        self.window.set_default_size(420, 280)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14, margin=22)
        self.window.add(box)
        self.title = Gtk.Label(label='选择要分享到手机的任务', xalign=0)
        self.pick = Gtk.ComboBoxText()
        for c in assistant.choices:
            self.pick.append_text(c.label)
        self.notice = Gtk.Label(xalign=0, wrap=True, max_width_chars=40)
        self.begin = Gtk.Button(label='确认当前任务 · 仅进度' if assistant.current else '选定任务 · 仅分享进度')
        self.begin.set_sensitive(False)
        self.stop = Gtk.Button(label='结束分享')
        self.stop.set_sensitive(False)
        details = Gtk.Label(label='手机只看活动状态和更新时间，最长 5 分钟。\n不共享消息正文，不能发送指令。', xalign=0)
        for item in (self.title, self.pick, details, self.notice, self.begin, self.stop):
            box.pack_start(item, False, False, 0)
        self.pick.connect('changed', lambda w: self.begin.set_sensitive(w.get_active() >= 0))
        self.begin.connect('clicked', lambda *_: self.perform(assistant.choose, self.pick.get_active()))
        self.stop.connect('clicked', lambda *_: self.perform(assistant.end))
        self.window.connect('delete-event', self.close)
        self.window.show_all()
        self.timer = GLib.timeout_add(600, self.perform)
        self.perform()

    def dismiss(self):
        if self.dialog is not None:
            self.dialog.destroy()
            self.dialog = None

    def review(self, status):
        Gtk = self.Gtk
        code, ticket = status['digits'], status['ticket']
        linking = status.get('linking', False)
        prompt = '请核对电脑关联码' if linking else '请核对自己手机上的数字'
        d = self.dialog = Gtk.MessageDialog(transient_for=self.window, modal=True,
            message_type=Gtk.MessageType.QUESTION, buttons=Gtk.ButtonsType.NONE,
            text=f'{prompt}：{code[:3]} {code[3:]}')
        d.set_title('小舒 · 关联本机助手' if linking else '小舒 · 确认进度分享')
        d.format_secondary_text('只关联本次电脑登录，不会自动打开任务。数字不一致请拒绝。' if linking else
                                f'{self.assistant.selected.label}\n仅分享进度，最多 5 分钟。数字不一致请拒绝。')
        d.add_button('拒绝', Gtk.ResponseType.CANCEL)
        d.add_button('关联这次登录' if linking else '允许查看 5 分钟', Gtk.ResponseType.OK)
        d.set_default_response(Gtk.ResponseType.CANCEL)

        def answer(dialog, response):
            if self.dialog is not dialog:
                return
            self.dismiss()
            self.perform(self.assistant.decide, ticket, response == Gtk.ResponseType.OK)

        d.connect('response', answer)
        d.show_all()

    def perform(self, callback=None, *args):
        a = self.assistant
        try:
            if callback:
                callback(*args)
            status = a.tick() if a.state != 'ended' else {'state':'ended'}
            phase = status['state']
            if phase == 'choose' and a.current:
                self.title.set_text('Freehand · 交给小舒关注')
                self.pick.set_active(a.proposal[0] if a.proposal else -1)
            message = {'link':'请在电脑小舒的任务页点“关联本机助手”。',
                       'choose':'请选择一项已获准的工作。',
                       'ready':'请在电脑小舒的任务页点“分享本机所选进度”。',
                       'offered':'请在自己的手机上解锁并点“接收电脑进度”。',
                       'pending':'正在等待本机确认。',
                       'active':f'正在分享进度 · 最多剩余 {status.get("seconds", 0)} 秒',
                       'ended':'本次查看已结束。再次分享需重新确认。'}[phase]
            if phase == 'choose' and a.current:
                message = status['message']
            if phase != 'pending':
                self.dismiss()
            elif self.dialog is None:
                self.review(status)
        except (OSError, ValueError, KeyError, TypeError):
            self.dismiss()
            phase = a.state = 'ended'
            message = '连接或操作未确认。请重新连接，勿沿用旧许可。'
        self.notice.set_text(message)
        self.pick.set_sensitive(phase == 'choose' and not a.current)
        self.begin.set_sensitive(phase == 'choose' and self.pick.get_active() >= 0)
        self.stop.set_sensitive(phase not in ('choose','ended'))
        return phase != 'ended'

    def close(self, *_):
        self.perform(self.assistant.end)
        self.dismiss()
        self.Gtk.main_quit()
        return False


def pipe_control(reader, writer):
    """Use a dedicated, already-open control pipe, never a socket exposed to Web."""
    def control(packet):
        data = (json.dumps(packet, ensure_ascii=True) + '\n').encode('ascii')
        if len(data) > 4096 or os.write(writer, data) != len(data):
            raise ValueError('invalid control request')
        with selectors.DefaultSelector() as selector:
            selector.register(reader, selectors.EVENT_READ)
            if not selector.select(2):
                raise TimeoutError('no control reply')
            raw = os.read(reader, 4097)
        if len(raw) > 4096 or not raw.endswith(b'\n') or raw.count(b'\n') != 1:
            raise ValueError('unexpected control reply')
        return raw.decode('utf-8').strip()
    return control


def run(control, member, reference, choices, *, current=False):
    """Caller provides the independent bounded pipe and pre-authorized local choices."""
    assistant = Assistant(control, member, reference, choices, current=current)
    try:
        window = DesktopWindow(assistant)
        window.Gtk.main()
    finally:
        assistant.end()
