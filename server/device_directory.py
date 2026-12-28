"""Request-local, allowlisted projection of existing L0 readings. Never dispatch actions."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .onkyo_eiscp import INPUT_LABELS

ROOMS = {'living_room': '客厅', 'kitchen': '厨房', 'study': '书房', 'bedroom': '卧室',
         'dining_room': '餐厅', 'balcony': '阳台', 'office': '办公室', 'hallway': '走廊'}
TERMINALS = {'phone': '手机', 'pad': '平板', 'desktop': '电脑', 'esp32_box': '房间盒子'}


def _room(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        return '未指定房间'
    return raw if raw in ROOMS.values() else ROOMS.get(raw.replace('-', '_'), '其他房间')


def _state(value: Any, yes: str, no: str) -> str:
    return yes if value is True else no if value is False else '状态未确认'


def _router_status(row: dict) -> str:
    if row.get('configured') is False:
        return '未接入'
    if row.get('reachable') is not True:
        return '状态未确认'
    uptime = row.get('uptime_s')
    duration = ''
    if type(uptime) is int and uptime >= 0:
        duration = f'，已运行 {uptime // 3600} 小时 {(uptime // 60) % 60} 分钟'
    route = _state(row.get('default_route'), '已配置', '未检测到')
    return f'可达{duration}，IPv4 默认路由{route}'


def _service_status(row: dict) -> str:
    if row.get('configured') is False:
        return '未配置'
    return _state(row.get('reachable'), '已连接', '暂不可达')


def _avr_status(avr: dict, zones: list) -> str:
    state = _state(avr.get('reachable', avr.get('online')), '可达', '暂不可达')
    if state != '可达':
        return state
    if avr.get('tcp_responding') is not True:
        return '可达，实时状态未确认'
    main = next((z for z in zones if isinstance(z, dict) and z.get('zone_id') == 'main'
                 and z.get('wired') is True), {})
    if main.get('power') == 'standby':
        return '可达，主区待机'
    if main.get('power') != 'on':
        return '可达，主区电源未确认'
    parts = ['可达', '主区开机']
    volume = main.get('volume')
    if type(volume) is int and 0 <= volume <= 100:
        parts.append(f'音量 {volume}')
    if type(main.get('muted')) is bool:
        parts.append('已静音' if main['muted'] else '未静音')
    if main.get('source') in INPUT_LABELS.values():
        parts.append('输入源 ' + main['source'])
    return '，'.join(parts)


def directory(inventory: dict, terminals: list) -> list[dict]:
    adapters = inventory.get('adapters')
    if not isinstance(adapters, dict):
        adapters = {}
    entries = []

    def add(key, kind, name, aliases, source, status, capabilities, *, rooms=(),
            access='L0 只读', count=1, checked_at=None):
        entries.append(dict(key=key, kind=kind, name=name, aliases=aliases, rooms=list(rooms),
                            source=source, status=status, capabilities=capabilities, access=access,
                            count=count, checked_at=checked_at))

    router = adapters.get('internet_router')
    if isinstance(router, dict):
        reboot = router.get('configured') is True and router.get('reboot_requires_confirmation') is True
        add('internet_router', 'device', 'Internet 路由器', ['主路由器', '上网路由器'], 'EdgeOS SSH',
            _router_status(router), ['运行时长', 'IPv4 默认路由'],
            access='L0 只读 · 重启需另行确认' if reboot else 'L0 只读')

    avr = adapters.get('onkyo')
    if isinstance(avr, dict):
        zones = avr.get('zones')
        rooms = sorted({_room(z.get('room_name')) for z in zones
                        if isinstance(z, dict) and z.get('wired') is True}) if isinstance(zones, list) else []
        state = _avr_status(avr, zones if isinstance(zones, list) else [])
        checked = avr.get('checked_at')
        add('onkyo', 'device', '安桥功放', ['Onkyo', '功放'], 'Onkyo 发现 / eISCP', state,
            ['可达性', '控制通道'], rooms=rooms,
            access='L0 只读 · L1 开关已开' if avr.get('control_enabled') is True else 'L0 只读',
            checked_at=checked if type(checked) is int and checked > 0 else None)

    ha = adapters.get('home_assistant')
    if isinstance(ha, dict):
        state = _service_status(ha)
        n = ha.get('entities_count')
        if state == '已连接' and type(n) is int and n >= 0:
            state += f'，共 {n} 个实体'
        add('home_assistant', 'service', 'Home Assistant', ['HA'], 'HA REST', state, ['实体汇总'])
    mcp = adapters.get('home_assistant_mcp')
    if isinstance(mcp, dict):
        add('home_assistant_mcp', 'service', 'HA MCP', ['家庭网关桥'], 'HA MCP',
            _service_status(mcp), ['桥接状态'])
    mqtt = adapters.get('mqtt')
    if isinstance(mqtt, dict):
        add('mqtt', 'service', 'MQTT', ['消息代理'], '本机配置',
            _state(mqtt.get('configured'), '已配置，连通性未确认', '未配置'), ['配置状态'])

    groups = Counter()
    for terminal in terminals:
        if not isinstance(terminal, dict) or terminal.get('online') is not True:
            continue
        kind = terminal.get('kind')
        if not isinstance(kind, str) or kind not in TERMINALS:
            kind = 'other'
        groups[kind, _room(terminal.get('room'))] += 1
    for (kind, room), count in sorted(groups.items()):
        add(f'terminal:{kind}:{room}', 'terminal', TERMINALS.get(kind, '其他终端'),
            ['小舒终端', kind], '卫星登记', '在线', ['连接状态'], count=count, rooms=[room])
    return entries
