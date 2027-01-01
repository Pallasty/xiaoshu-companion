"""Small, on-demand projections for the parent's personal conversation."""
from __future__ import annotations

import asyncio
import re

from . import node_directory as nodes
from .task_broker import member_call


_PREFIX = re.compile(r'^(?:小舒|小树)?(?:请)?(?:帮我)?(?:看看|看一下|查一下|查查|检查一下)?(?:那)?')
_STATE = (r'(?:现在|目前|当前)?(?:都)?(?:的)?(?:怎么样了?|忙吗|忙不忙|在(?:忙|做|干)什么|'
          r'在线吗|还在工作吗|能用吗|可用吗|状态如何|状态|运行情况|呢)')
_REQUESTS = {
    'overview': rf'家庭计算中心|家里有哪些电脑(?:可以用)?|(?:家里|家庭|我家|家中)的?(?:电脑|工作站|计算节点){_STATE}',
    'local': rf'(?:家庭智能主机|主工作站|主机|本机|Linux工作站){_STATE}',
    'windows': rf'(?:Windows|Win)(?:电脑|工作站|主机)?{_STATE}',
    'compare': r'(?:家里)?哪台(?:电脑|工作站)(?:现在)?(?:比较|更|最)?(?:空闲|闲|有空|不忙)',
    'model': rf'本地(?:大)?模型{_STATE}',
    'bridge': rf'(?:Agent-?Bridge|AB){_STATE}',
    'action': r'Action-?Bridge(?:现在)?(?:能做什么|有什么能力|接入了吗|能用吗|可以做什么)',
}


def requested(text: str) -> str | None:
    if len(text) > 80:
        return None
    subject = _PREFIX.sub('', re.sub(r'[\s，,。！？!?]', '', text))
    return next((key for key, pattern in _REQUESTS.items() if re.fullmatch(pattern, subject, re.I)), None)


def _cpu(samples):
    for value in samples:
        match = re.fullmatch(r'CPU (100|[1-9]?[0-9])%', value)
        if match:
            return int(match[1])
    return None


def _load(label, percent):
    return f'{label} CPU 占用 {percent}%' if percent is not None else f'{label} CPU 占用未确认'


def _windows(rows):
    if not rows:
        return 'Windows 工作站状态未确认', None
    row, = rows
    details = row['capabilities']
    # A fresh AB signal alone says nothing about Windows resources or task execution.
    fresh = re.fullmatch(r'Windows (?:节点已响应|身份已核实)（(60|[1-5]?[0-9]) 秒前）', row['status'])
    if fresh:
        cpu = _cpu(details)
        text = _load('Windows 工作站', cpu) if cpu is not None else 'Windows 工作站有响应'
        return f'{text}（{fresh[1]} 秒前）', cpu
    note = 'Windows 工作站状态未确认'
    if any(re.fullmatch(r'AB (?:会话)?心跳有效（(?:60|[1-5]?[0-9]) 秒前）', d) for d in details):
        note += '，仅有近期 AB 心跳'
    elif any(d in ('节点响应已过期', '系统快照已过期') for d in details):
        note += '，上次记录已过期'
    return note, None


async def _focus(runtime, grant, member):
    fh = runtime.freehand_sessions
    ref = fh.focus.get(member)
    if not ref:
        return None
    info = await nodes._bounded(member_call(runtime, grant, fh.session_info, ref.sid))
    return ref, info


def _focus_line(runtime, member, result):
    ref, info = result
    if runtime.freehand_sessions.focus.get(member) is not ref or not info or info['updated'] < ref.updated:
        return '关注任务的变化未确认'
    return '关注后有新记录，结果未确认' if info['updated'] > ref.updated else '关注后未见新记录'


async def answer(kind, runtime, grant, member, *, allow_tasks):
    def card(text, *points):
        return text, {'kind': 'compute_status', 'scope': kind, 'title': '家庭计算中心', 'points': list(points)}

    if kind == 'action':
        return card('Action-Bridge 是本地实验工具，尚未接入小舒执行。',
                    '能力说明 · 非实时状态', '固定场景：表单验证、过门与绕障模拟', '目前不能从这里启动实验')
    if kind == 'model':
        ok = await nodes._bounded(runtime.router.check_fast_llm_health())
        state = '本地模型接口可达' if ok is True else '本地模型接口状态未确认'
        return card(state + '。', state, '仅检查接口，未发起推理')
    if kind == 'bridge':
        status = await nodes._bounded(runtime.ab.get_status())
        state = 'Agent Bridge 服务可达' if status and status.reachable is True else 'Agent Bridge 服务状态未确认'
        return card(state + '。', state, '不代表任务正在运行')

    probes = {}
    if kind == 'overview':
        probes['ab'] = nodes._bounded(runtime.ab.get_status())
        probes['model'] = nodes._bounded(runtime.router.check_fast_llm_health())
    if kind in ('local', 'overview', 'compare'):
        probes['cpu'] = nodes._bounded(asyncio.to_thread(nodes._cpu))
    if kind in ('overview', 'windows', 'compare') and allow_tasks:
        probes['windows'] = nodes.snapshot(runtime, allow_presence=True, profiles_only={'windows'},
                                           cpu_only=kind == 'compare')
    if kind == 'overview' and allow_tasks:
        probes['focus'] = _focus(runtime, grant, member)
    data = dict(zip(probes, await asyncio.gather(*probes.values())))
    rows, _ = data.get('windows', ([], None))
    if rows:
        await nodes.recheck_windows(rows)
    windows, remote = _windows(rows)
    if kind == 'windows':
        return card(windows + '。', windows)
    local = _cpu([data.get('cpu') or ''])
    if kind == 'compare':
        if local is None or remote is None:
            result = '缺少近期 CPU 数据，还不能比较两台电脑。'
        elif local == remote:
            result = '两台电脑采样时的 CPU 占用相同。'
        else:
            result = ('主工作站' if local < remote else 'Windows 工作站') + '的 CPU 占用较低。'
        return card(result, _load('主工作站', local), windows, '仅比较 CPU，不代表整机空闲')

    main = _load('主工作站', local)
    if kind == 'local':
        return card(main + '。', main, '仅表示本次 CPU 采样')
    services = ('AB 可达' if data['ab'] and data['ab'].reachable is True else 'AB 未确认') + ' · ' + (
        '本地模型接口可达' if data['model'] is True else '本地模型未确认')
    facts = [main, windows]
    if data.get('focus'):
        facts.append(_focus_line(runtime, member, data['focus']))
    return card('。'.join(facts) + '。', *facts, services)
