"""Bounded status summaries. Never quote arbitrary adapter or terminal strings."""
from __future__ import annotations

import re
from typing import Any

# Match whole requests, not a keyword inside a diagnosis, command or specific device question.
_PREFIX = re.compile(
    r'^(?:你好)?(?:小舒|小树)?(?:我们|咱们)?(?:现在|先|当前)?(?:来)?(?:请)?(?:你能)?(?:帮我)?'
    r'(?:检查|查看|看看|看一下|查询|查查|查|列出|确认)?(?:一下)?(?:当前|现在)?(?:你能看见)?'
)
_HOME = re.compile(
    r'(?:家里|家中|我家|家庭)(?:的)?(?:现在)?(?:有哪些|有什么|有多少|有几台)?(?:你可见的|你能看到的|在线的|智能)?'
    r'设备(?:的)?(?:状态|清单|列表|情况)?(?:怎么样|如何)?'
)
_ROUTER = re.compile(r'(?:家里|家庭|我家)?(?:的)?(?:Internet|互联网|上网|主)?路由器(?:的)?(?:状态|运行情况|在线吗|运行多久了|正常吗)?(?:怎么样|如何)?', re.I)


def router_only(text: str) -> bool:
    clean = re.sub(r'[\s，,。？?！!]', '', text)
    return bool(_ROUTER.fullmatch(_PREFIX.sub('', clean, count=1)))


_SELF = re.compile(
    r'(?:你|小舒|小树|助手)(?:自己)?(?:现在|当前|目前)?(?:的)?(?:最新的)?'
    r'(?:运行状态|状态|运行情况|正常吗|在线吗|运行得怎么样|工作正常吗)(?:怎么样|如何)?'
)


def requested_status(text: str) -> tuple[str, ...]:
    """Return at most two explicit checks. Unknown clauses stay on the existing path."""
    if len(text) > 80:
        return ()
    clean = re.sub(r'[\s，,。？?！!]', '', text)
    clauses = re.split(r'以及|还有|另外|和|与|、', clean)
    if len(clauses) > 2:
        return ()
    requests = []
    for clause in clauses:
        subject = _PREFIX.sub('', clause, count=1)
        if _HOME.fullmatch(subject) or _ROUTER.fullmatch(subject):
            requests.append('home_status')
        elif _SELF.fullmatch(subject) or _SELF.fullmatch(clause):
            requests.append('assistant_status')
        else:
            return ()
    return tuple(dict.fromkeys(requests))


def _state(value: Any, yes: str, no: str) -> str:
    if value is True:
        return yes
    if value is False:
        return no
    return '未确认'


def _terminal_summary(terminals: list[Any]) -> str:
    kinds = {'phone': '手机', 'pad': '平板', 'desktop': '电脑', 'esp32_box': '房间盒子'}
    counts: dict[str, int] = {}
    for terminal in terminals:
        if not isinstance(terminal, dict) or terminal.get('online') is not True:
            continue
        kind = terminal.get('kind')
        label = kinds.get(kind, '其他终端') if isinstance(kind, str) else '其他终端'
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return '未确认有在线终端'
    return '小舒在线终端：' + '、'.join(f'{n} 台{label}' for label, n in counts.items())


def _router_summary(router: Any) -> str:
    if not isinstance(router, dict) or router.get('configured') is False:
        return '未接入 Internet 路由器'
    if router.get('reachable') is not True:
        return '暂时无法确认 Internet 路由器状态'
    uptime = router.get('uptime_s')
    duration = f'，已运行 {uptime // 3600} 小时 {(uptime // 60) % 60} 分钟' if type(uptime) is int else ''
    route = _state(router.get('default_route'), '已配置', '未检测到')
    return f'Internet 路由器可达{duration}，IPv4 默认路由{route}'


def _inventory(data: dict[str, Any], only_router: bool) -> str:
    devices = data.get('devices')
    adapters = devices.get('adapters') if isinstance(devices, dict) else None
    parts = []
    if only_router:
        return _router_summary(adapters.get('internet_router') if isinstance(adapters, dict) else None) + '。'
    if isinstance(adapters, dict):
        router = adapters.get('internet_router')
        if isinstance(router, dict) and router.get('configured'):
            parts.append(_router_summary(router))
        avr = adapters.get('onkyo')
        if isinstance(avr, dict):
            state = _state(avr.get('reachable', avr.get('online')), '可达', '暂不可达')
            if avr.get('reachable') is True and avr.get('tcp_responding') is False:
                state += '，实时状态未确认'
            parts.append('安桥功放' + state)
        ha = adapters.get('home_assistant')
        if isinstance(ha, dict):
            state = _state(ha.get('reachable'), '已连接', '暂不可达')
            if ha.get('configured') is False:
                state = '未配置'
            elif ha.get('reachable') is True:
                count = ha.get('entities_count')
                if type(count) is int and count >= 0:
                    state += f'，共 {count} 个实体'
            parts.append('Home Assistant ' + state)
    if not parts:
        parts.append('暂时无法确认已接入的家电')
    if isinstance(data.get('terminals'), list):
        parts.append(_terminal_summary(data['terminals']))
    return '；'.join(parts) + '。'


def summarize(name: str, data: dict[str, Any], *, only_router: bool = False) -> str:
    if data.get('ok') is not True:
        subject = '家庭设备' if name == 'home_status' else '小舒运行'
        return f'暂时无法确认{subject}状态。'
    if name == 'home_status':
        return _inventory(data, only_router)
    return '，'.join((
        '本地模型' + _state(data.get('local_model_ok'), '正常', '暂不可用'),
        '记忆桥' + _state(data.get('agent_bridge_connected'), '已连接', '未连接'),
        '家庭记忆' + _state(data.get('family_memory_ready'), '就绪', '未就绪'),
    )) + '。'
