"""Explicit, request-local HA reads. No discovery, model tools, history or control token."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .device_directory import ROOMS
from .ha_mcp_adapter import extract_entity_domain, validate_lan_ha_url

_LABEL = re.compile(r'[\u4e00-\u9fffA-Za-z0-9]{1,16}')
_KINDS = {'light': '灯', 'fan': '风扇', 'temperature': '温度', 'humidity': '湿度'}
_PREFIX = re.compile(r'^(?:小舒|小树)?(?:请)?(?:帮我)?(?:看看|查看|检查|查查|查询|查)?(?:一下)?(?:家里|家中|我家|家庭)?(?:现在|目前|当前)?')
_SUFFIX = re.compile(r'(?:现在|目前|当前)?(?:是|的)?(?:什么状态|状态怎么样|状态如何|状态|开着吗|打开了吗|关了吗|是多少|多少度|是多少度)$')


@dataclass(frozen=True)
class Entity:
    entity_id: str
    room: str
    name: str
    aliases: tuple[str, ...]
    kind: str

    @property
    def label(self) -> str:
        return self.room + self.name

    @classmethod
    def parse(cls, row):
        if not isinstance(row, dict) or set(row) - {'entity_id', 'room', 'name', 'aliases', 'metric'}:
            raise ValueError('bad mapping')
        eid = row.get('entity_id')
        if not isinstance(eid, str) or not re.fullmatch(r'[a-z]+\.[a-z0-9_]{1,96}', eid):
            raise ValueError('invalid entity')
        domain = extract_entity_domain(eid)
        kind = row.get('metric') if domain == 'sensor' else domain
        if not ((domain in ('light', 'fan') and 'metric' not in row) or
                (domain == 'sensor' and kind in ('temperature', 'humidity'))):
            raise ValueError('domain or metric not permitted')
        room = row.get('room')
        aliases, name = row.get('aliases', []), row.get('name')
        if (not isinstance(room, str) or room not in ROOMS or not isinstance(aliases, list)
                or len(aliases) > 4 or not all(isinstance(x, str) and _LABEL.fullmatch(x) for x in [name, *aliases])):
            raise ValueError('invalid room or label')
        return cls(eid, ROOMS[room], name, tuple(aliases), kind)

    def project(self, payload) -> str:
        if not isinstance(payload, dict) or payload.get('entity_id') != self.entity_id:
            return '未确认'
        state = payload.get('state')
        if not isinstance(state, str):
            return '未确认'
        if state == 'unavailable':
            return '不可用'
        if self.kind in ('light', 'fan'):
            return {'on': '开启', 'off': '关闭'}.get(state, '未确认')
        attrs = payload.get('attributes')
        if not isinstance(attrs, dict) or attrs.get('device_class') != self.kind:
            return '未确认'
        unit = attrs.get('unit_of_measurement')
        if not re.fullmatch(r'-?\d{1,3}(?:\.\d{1,6})?', state):
            return '未确认'
        value = float(state)
        if self.kind == 'humidity' and unit == '%' and 0 <= value <= 100:
            return f'{value:g}%'
        if self.kind == 'temperature' and unit in ('°C', '°F') and -150 <= value <= 400:
            return f'{value:g}{unit}'
        return '未确认'


@dataclass(frozen=True)
class Query:
    mode: str
    entities: tuple[Entity, ...]


class ReadonlyHA:
    def __init__(self, base_url='', token='', rows=None, *, transport=None):
        self.entities = ()
        self.status = '未接入'
        if rows is None and not base_url and not token:
            return
        url = urlsplit(base_url)
        # Accept only pinned LAN literals, with bearer over TLS except on loopback.
        if (not validate_lan_ha_url(base_url)[0] or url.path not in ('', '/') or url.query or url.fragment
                or url.username is not None or url.password is not None or '%' in base_url
                or url.port == 0 or not url.hostname):
            raise ValueError('invalid HA endpoint')
        host = ipaddress.ip_address(url.hostname)
        if url.scheme != 'https' and not host.is_loopback:
            raise ValueError('TLS required')
        if not re.fullmatch(r'[!-~]{1,4096}', token) or not isinstance(rows, list) or not 1 <= len(rows) <= 24:
            raise ValueError('invalid configuration')
        self.entities = tuple(Entity.parse(row) for row in rows)
        if (len({e.entity_id for e in self.entities}) != len(rows)
                or len({e.label for e in self.entities}) != len(rows)):
            raise ValueError('duplicate mapping')
        self._base = base_url.rstrip('/')
        self._token = token
        self._transport = transport
        self.status = '已配置'

    @classmethod
    def configured(cls):
        path = os.getenv('XIAOSHU_HA_READ_CONFIG')
        if not path:
            return cls()
        try:
            config = Path(path)
            info = config.stat(follow_symlinks=False)
            if (not config.is_absolute() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                    or info.st_uid != os.geteuid() or info.st_size > 65536):
                raise ValueError('private config required')
            data = json.loads(config.read_text('utf-8'))
            if not isinstance(data, dict) or set(data) != {'url', 'token', 'entities'}:
                raise ValueError('invalid config')
            return cls(data['url'], data['token'], data['entities'])
        except (ValueError, OSError, TypeError, AttributeError, RecursionError):
            reader = cls()
            reader.status = '配置无效'
            return reader

    def query(self, text: str) -> Query | None:
        if len(text) > 80:
            return None
        subject = _PREFIX.sub('', re.sub(r'[\s，,。？?！!]', '', text), count=1)
        room = next((r for r in ROOMS.values() if subject.startswith(r)), '')
        if room:
            subject = subject[len(room):].removeprefix('的').removeprefix('现在')
        rows = tuple(e for e in self.entities if not room or e.room == room)
        if re.fullmatch(r'有?哪些灯(?:是|还|正在)?(?:开着|亮着|开启)(?:的|了)?', subject):
            return Query('lights', tuple(e for e in rows if e.kind == 'light'))
        if re.fullmatch(r'有?哪些(?:HA|家庭)?设备(?:已经|现在)?(?:离线|不可用)了?', subject):
            return Query('unavailable', rows)
        match = _SUFFIX.search(subject)
        if not match:
            return None
        target = subject[:match.start()]
        if target in ('空调', '窗帘', '门锁'):
            return Query('restricted', ())
        matches = tuple(e for e in rows if target in (e.name, *e.aliases, _KINDS[e.kind]))
        if matches or target in _KINDS.values():
            return Query('one', matches)
        return None

    async def _get(self, client, entity):
        try:
            async with client.stream('GET', '/api/states/' + entity.entity_id) as response:
                if response.status_code != 200:
                    return '未确认'
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > 65536:
                        return '未确认'
                return entity.project(json.loads(buf))
        except (httpx.HTTPError, ValueError, RecursionError):
            return '未确认'

    async def read(self, rows):
        if not rows:
            return []
        values = ['未确认'] * len(rows)
        async with httpx.AsyncClient(base_url=self._base, transport=self._transport, timeout=1.8,
                                     limits=httpx.Limits(max_connections=4), trust_env=False,
                                     follow_redirects=False, headers={'Authorization': 'Bearer ' + self._token}) as client:
            async def fetch(i, entity):
                if entity in self.entities:
                    values[i] = await self._get(client, entity)
            try:
                async with asyncio.timeout(4):
                    await asyncio.gather(*(fetch(i, e) for i, e in enumerate(rows)))
            except TimeoutError:
                pass  # Keep completed reads; no retry and no stale fallback.
        return values

    async def directory(self):
        values = await self.read(self.entities)
        return [dict(key=f'ha_read:{i}', kind='device', name=e.name, rooms=[e.room], aliases=list(e.aliases),
                     source='HA REST · 只读', status=value, capabilities=[_KINDS[e.kind] + '状态'],
                     access='L0 仅查看', count=1, checked_at=None)
                for i, (e, value) in enumerate(zip(self.entities, values))]

    async def answer(self, query: Query) -> str:
        if query.mode == 'restricted':
            return '此类设备未开放只读查询。'
        if not self.entities:
            return f'家庭实体只读通道{self.status}，无法确认设备状态。'
        rows = query.entities
        if not rows:
            return '没有匹配的已授权实体。'
        if query.mode == 'one' and len(rows) > 1:
            return '找到多个匹配项，请指定房间和设备名：' + '、'.join(e.label for e in rows[:6]) + '。'
        values = await self.read(rows)
        if query.mode == 'one':
            return f'{rows[0].label}：{values[0]}。'
        wanted = '开启' if query.mode == 'lights' else '不可用'
        matches = [e.label for e, v in zip(rows, values) if v == wanted]
        names = '、'.join(matches[:6]) + (f'等 {len(matches)} 项' if len(matches) > 6 else '')
        answer = '已授权的 HA 实体中，' + (f'{wanted}：{names}。' if names else f'未查到确认{wanted}的项。')
        uncertain = values.count('未确认') + (values.count('不可用') if query.mode == 'lights' else 0)
        if uncertain:
            answer += f'另有 {uncertain} 项状态未确认。'
        if query.mode == 'unavailable':
            answer += '不可用不一定是设备离线。'
        return answer
