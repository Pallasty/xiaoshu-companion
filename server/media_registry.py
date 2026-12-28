"""Offline, minimized HA media registration snapshot. No HA state or network access.

Run as a standalone script on the HA host; consume only the private projection here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import time

# Fixed profiles, not display names supplied by remote integrations.
_MODELS = {
    ('apple_tv', 'apple', 'apple tv 3'): 'apple_tv3',
    ('dlna_dmr', 'huawei technologies co., ltd', 'set top box'): 'huawei_box',
    ('cast', 'onkyo and pioneer', 'onkyo pr-rz5100'): 'onkyo_cast',
}
_MEDIA = {
    'apple_tv3': ('Apple TV 3', ['苹果电视', 'Apple TV', 'AppleTV'], 'Apple TV'),
    'huawei_box': ('华为机顶盒', ['电视盒', '华为盒子', 'Huawei', 'DLNA'], 'DLNA DMR'),
}
_UNKNOWN = '房间待确认'
_ROOMS = frozenset(('客厅', '厨房', '书房', '卧室', '餐厅', '阳台', '办公室', '走廊'))


def snapshot(entities, devices, areas, *, paired_cast: str):
    """Filter on the HA host. Only an operator-verified Cast reference may join eISCP."""
    rooms = {a['id']: a['name'] for a in areas if a.get('name') in _ROOMS}
    enabled = {d['id']: d for d in devices if not d.get('disabled_by')}
    grouped = {}
    for entity in entities:
        eid = entity['entity_id']
        device = enabled.get(entity.get('device_id'))
        if not device or entity.get('disabled_by') or not eid.startswith('media_player.'):
            continue
        profile = _MODELS.get((entity['platform'], str(device.get('manufacturer')).casefold(),
                               str(device.get('model')).casefold()))
        if not profile or (profile == 'onkyo_cast' and paired_cast != eid):
            continue
        area = entity.get('area_id') or device.get('area_id')
        grouped.setdefault((profile, device['id']), set()).add(rooms.get(area, _UNKNOWN))
    items = [{'profile': profile, 'room': next(iter(labels)) if len(labels) == 1 else _UNKNOWN}
             for (profile, _), labels in sorted(grouped.items())]
    return {'captured_at': int(time.time()), 'items': items}


def _load(path):
    if not Path(path).is_absolute():
        raise ValueError('absolute path required')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        info = os.fstat(f.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size > 16384):
            raise ValueError('invalid file or permissions')
        data = json.loads(f.read(16385))
    if not isinstance(data, dict) or set(data) != {'captured_at', 'items'}:
        raise ValueError('invalid snapshot')
    ts, items = data['captured_at'], data['items']
    if type(ts) is not int or not 0 < ts <= time.time() + 60 or not isinstance(items, list) or len(items) > 64:
        raise ValueError('invalid metadata')
    for row in items:
        if (not isinstance(row, dict) or set(row) != {'profile', 'room'}
                or row['profile'] not in _MODELS.values() or row['room'] not in _ROOMS | {_UNKNOWN}):
            raise ValueError('unknown media profile or room')
    return ts, items


def enrich(entries: list[dict]) -> str:
    """Parent-only. Never propagate registry state to voice, public APIs or control paths."""
    path = os.getenv('XIAOSHU_MEDIA_REGISTRY')
    if not path:
        return '未导入'
    try:
        ts, items = _load(path)
    except (ValueError, OSError, TypeError, RecursionError):
        return '快照不可用'
    avr = next((row for row in entries if row['key'] == 'onkyo'), None)
    for i, item in enumerate(items):
        profile = item['profile']
        if profile == 'onkyo_cast':
            if avr and 'Google Cast' not in avr['aliases']:
                avr['aliases'].extend(['Google Cast', 'PR-RZ5100'])
                avr['source'] += ' · HA Google Cast（仅登记）'
            continue
        name, aliases, protocol = _MEDIA[profile]
        entries.append(dict(key=f'media:{i}', kind='media', name=name, aliases=aliases,
                            rooms=[item['room']], source='HA 登记 / ' + protocol,
                            status='已登记，未读取在线或播放状态', capabilities=['身份映射'],
                            access='仅元数据', count=1, checked_at=None))
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(ts))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export media registration metadata only')
    parser.add_argument('--paired-cast', default='', help='verified Cast entity for the local AVR')
    args = parser.parse_args()

    def registry(kind):
        data = json.loads(Path(f'core.{kind}_registry').read_bytes())['data']
        return data[kind + 's' if kind != 'entity' else 'entities']

    print(json.dumps(snapshot(registry('entity'), registry('device'), registry('area'),
                              paired_cast=args.paired_cast)))
