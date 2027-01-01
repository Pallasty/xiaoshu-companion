"""P4-B3: one explicit, ephemeral task reference per member, never a grant."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

from . import task_results


@dataclass(frozen=True, eq=False)
class Checkpoint:
    sid: str
    updated: int
    expires: float
    sample: task_results.Sample | None = field(default=None, repr=False)
    topic: str | None = None


class TaskFocus:
    ttl = 30 * 60
    now = staticmethod(time.monotonic)

    def __init__(self):
        self._entries: dict[str, Checkpoint] = {}
        # Short-lived reason only. Never keep a cancelled/expired SID or sample.
        self._ended: dict[str, tuple[str, float]] = {}

    def set(self, member: str, info: dict, *, sample: task_results.Sample | None = None) -> None:
        # Only a local selection can tag work, never a project path, title or query.
        topic = 'xiaoshu' if info.get('topic') == 'xiaoshu' and re.fullmatch(r'work-[0-9a-f]{32}', info['id']) else None
        self._entries[member] = Checkpoint(info['id'], info['updated'], self.now() + self.ttl, sample, topic)
        self._ended.pop(member, None)

    def get(self, member: str) -> Checkpoint | None:
        current = self._entries.get(member)
        if current and self.now() >= current.expires:
            self.clear(member)
            self._ended[member] = ('expired', current.expires + self.ttl)
            return None
        return current

    def clear(self, member: str) -> None:
        self._entries.pop(member, None)
        self._ended.pop(member, None)

    def end(self, member: str, reason: str) -> None:
        if reason not in ('cancelled', 'unavailable'):
            raise ValueError('invalid end reason')
        if self.get(member) is not None:
            self.clear(member)
            self._ended[member] = (reason, self.now() + self.ttl)

    def status(self, member: str) -> tuple[str, int]:
        current = self.get(member)
        if current:
            return 'active', max(1, math.ceil(current.expires - self.now()))
        reason, until = self._ended.get(member, ('missing', 0))
        if self.now() >= until:
            self._ended.pop(member, None)
            return 'missing', 0
        return reason, 0

    def reset(self) -> None:
        self._entries.clear()
        self._ended.clear()


@dataclass(frozen=True)
class LastAnswer:
    # Local to one conversation. A new selection is a different object, even for the same SID.
    focus: Checkpoint
    updated: int
    at: float


def _compact(text: str) -> str:
    return re.sub(r'[\s，。？！,.?!、]', '', text)


_COMPLETION = r'(?:完成|做好|做完|跑完|结束|好)了(?:吗|没|没有)'
_RESULT = {
    'tests': r'测试(?:通过|过|成功)了(?:吗|没|没有)',
    'acceptance': r'(?:本人)?验收(?:通过)?了(?:吗|没|没有)',
    'execution': r'执行(?:完|结束)了(?:吗|没|没有)',
    'deployment': r'(?:发布|部署|上线)了(?:吗|没|没有)',
    'result': rf'(?:有结果了?吗|结果怎么样|结果如何|办好了吗|{_COMPLETION})',
}
_RESULT_QUERY = '|'.join(_RESULT.values())
_PROGRESS = (r'怎么样了?|什么情况|有(?:新)?(?:进展|更新|消息|变化|结果)吗|做到哪(?:一步|儿)?了|'
             r'需要我(?:回复|确认)吗|需要我做什么吗?|最近(?:一次)?(?:是)?什么时候更新的?|在等我(?:回复|确认)?吗|卡住了吗|'
             rf'到哪一步了|{_RESULT_QUERY}|还有?在(?:运行|跑|做)吗|'
             r'(?:进展|进度|状态)(?:如何)?')


def asks_xiaoshu(text: str) -> bool:
    return bool(re.fullmatch(
        rf'(?:小舒|小树)?(?:请)?(?:帮我)?(?:看看|查一下)?(?:我们(?:正在|在)?(?:开发|研发)的)?'
        rf'小舒(?:研发|开发)?(?:项目|任务|工作)(?:现在|最近|的)?(?:{_PROGRESS})(?:呢|啊|呀)?', _compact(text)))


def source_matches(text: str, ref: Checkpoint) -> bool:
    if asks_xiaoshu(text):
        return ref.topic == 'xiaoshu'
    if re.search('codex', text, re.I):
        return ref.sid.startswith('codex-')
    return not (ref.sid.startswith('codex-') and re.search('freehand|弗里汉德', text, re.I))


def asks_status(text: str) -> bool:
    return bool(re.fullmatch(
        r'(?:小舒|小树)?(?:帮我)?(?:看看|查一下|查看)?(?:我的?)?(?:跨端)?关注'
        r'(?:状态|还有效吗|还剩多久|到期了吗|过期了吗|任务了吗|了任务吗)', _compact(text)))


def describe_status(state: str, seconds: int) -> str:
    if state == 'active':
        duration = '不到 1 分钟' if seconds < 60 else f'约 {math.ceil(seconds / 60)} 分钟'
        return f'已关注一项工作，还剩{duration}。关注不代表手机已获准查看进度。'
    return {
        'missing': '当前没有关注任务。在电脑上选定一项工作并确认跨端关注；刷新列表不会自动关注。',
        'expired': '30 分钟的跨端关注已过期。请在电脑上重新确认这项工作。',
        'cancelled': '这项跨端关注已取消。需要继续查看时，请在电脑上重新选定。',
        'unavailable': '原会话已不可用。请在电脑上核对来源和查看权限，再重新关注。',
    }[state]


def is_followup(text: str) -> bool:
    if asks_status(text):
        return True
    if asks_xiaoshu(text):
        return True
    if re.fullmatch(rf'(?:小舒)?(?:我关注的)?Codex(?:那[个项])?(?:工作|任务|会话|线程)?(?:现在)?(?:{_PROGRESS})[呢啊呀]?',
                    _compact(text), re.I):
        return True
    if re.fullmatch(r'(?:小舒|小树)?那?我关注的任务呢', _compact(text)):
        return True
    match = re.fullmatch(
        r'(?:小舒|小树)?(?:请)?(?:帮我)?(?P<check>看看|查一下|检查一下|再查一下)?'
        r'(?:(?:刚才|刚刚|之前|上次|方才)(?:的)?(?:那[个项])?|(?:我)?(?:关注|跨端关注)的)'
        r'(?:Freehand|弗里汉德|Codex)?(?:任务|会话|工作)(?:现在|目前|最新|的|现在的|的最新)?'
        rf'(?P<question>{_PROGRESS})?(?:呢|啊|呀)?', _compact(text), re.I)
    return bool(match and (match['check'] or match['question']))


def continues_answer(text: str, last: LastAnswer | None) -> bool:
    compact = _compact(text)
    # The card action must never fall through to an ordinary model or pick a new task.
    if compact == '再查这项任务的进度':
        return True
    return bool(last and time.monotonic() - last.at < 120 and re.fullmatch(
        rf'(?:小舒|小树)?(?:那|它)?(?:现在呢|再查一下|再看看|(?:现在)?(?:{_PROGRESS})(?:呢|啊|呀)?)', compact))


_CODEX = {
    'approval': 'Codex 正在等你确认，请到电脑上查看请求',
    'input': 'Codex 正在等你回复，请到电脑上补充信息',
    'waiting_both': 'Codex 正在等你确认和回复，请到电脑上查看',
    'running': 'Codex 正在运行，暂未报告需要你操作',
    'idle': 'Codex 会话现在空闲，但不一定已经做完了',
    'unloaded': '这个 Codex 服务没有加载该会话，无法确认它是否仍在运行',
    'error': 'Codex 报告系统错误，无法确认任务结果',
}


def answer(question: str, checkpoint: Checkpoint, info: dict, last: LastAnswer | None) -> tuple[str, dict]:
    codex = checkpoint.sid.startswith('codex-')
    states = _CODEX if codex else {'running': '会话运行中', 'idle': '会话空闲', 'unknown': '运行状态未确认'}
    state = states[info['activity']]
    updated = time.strftime('%m月%d日 %H:%M', time.localtime(info['updated']))
    baseline = last.updated if last else checkpoint.updated
    since = '上次查询后' if last else '自关注后'
    noun = '线程更新' if codex else '新记录'
    change = since + ('有' if info['updated'] > baseline else '未见') + noun
    if info['updated'] < baseline:
        change = '记录时间比之前早，无法判断是否有更新'
    compact = _compact(question)
    intent = next((kind for kind, pattern in _RESULT.items() if re.search(pattern, compact)), None)
    if checkpoint.sample is not None:
        text, details = task_results.explain(checkpoint.sample, info.get('id'), info['updated'], intent or 'result')
        return text, {'kind': 'task_focus', 'title': '任务结果 · 演示', 'points': [state, change, *details]}
    if intent and intent != 'result':
        missing = {'tests': '没有可核对的测试结果', 'acceptance': '没有本人验收记录',
                   'execution': '没有执行结束的回执', 'deployment': '没有正式部署回执'}
        text = f'{missing[intent]}。{change}。'
    elif intent == 'result':
        text = f'还不能确认是否做完了。{change}。'
    elif codex:
        text = f'{state}。{change}。'
    elif '什么时候更新' in compact:
        text = f'最近记录是 {updated}。{state}。'
    elif re.search('需要我|在等我|卡住', compact):
        text = f'{state}。仅凭活动状态，无法确认是否卡住或需要你操作。'
    elif info['activity'] == 'idle':
        text = f'{change}。会话现在空闲，但不一定已经做完了。'
    else:
        text = f'{change}。{state}。'
    title = 'Codex · 我关注的任务' if codex else '我关注的任务'
    if checkpoint.topic == 'xiaoshu':
        title = '小舒研发 · 工作进度'
        if asks_xiaoshu(question):
            text = '小舒研发：' + text
    card = {'kind': 'task_focus', 'title': title,
            'points': [state, ('线程更新' if codex else '最近记录') + f' · {updated}', '最终结果 · 尚未确认']}
    return text, card
