"""Synthetic metadata only. No real HA identifiers or state requests."""
import json
import time

import pytest

from server import app as api
from server import media_registry as media
from tests.test_daily_readonly_role_workflows import admin, env  # noqa: F401
from tests.test_device_directory import PATH, evidence


def sample():
    devices = [dict(id=k, manufacturer=m, model=model, area_id=room) for k, m, model, room in (
        ('dev-one', 'Apple', 'Apple TV 3', 'custom'),
        ('dev-two', 'HUAWEI Technologies CO., LTD', 'Set Top Box', 'room'),
        ('dev-three', 'Onkyo And Pioneer', 'Onkyo PR-RZ5100', None))]
    entities = [dict(device_id=d['id'], platform=platform, entity_id='media_player.'+platform,
                     name='private-name') for platform, d in zip(('apple_tv','dlna_dmr','cast'), devices)]
    areas = [dict(id='room',name='客厅'),dict(id='custom',name='private-room')]
    return entities, devices, areas


def export():
    return media.snapshot(*sample(), paired_cast='media_player.cast')


def test_projection_deduplicates_and_excludes_other_entities():
    es, ds, areas = sample()
    es += [dict(es[0],entity_id='media_player.second'),dict(es[1],entity_id='remote.tv'),
           dict(es[2],entity_id='media_player.other', device_id='ignored')]
    ds.append(dict(ds[2],id='ignored'))
    data = media.snapshot(es, ds, areas, paired_cast='media_player.cast')
    assert data['items']==export()['items'] and len(data['items'])==3
    assert not any(x in json.dumps(data) for x in ('private','media_player','dev-','ignored'))
    assert len(media.snapshot(es, ds, areas, paired_cast='')['items'])==2
    es[1]['disabled_by']='user'
    ds[0]['disabled_by']='integration'
    ds[2]['model']='wrong'
    assert not media.snapshot(es, ds, areas, paired_cast='media_player.cast')['items']


def test_area_override_and_distinct_same_model():
    es, ds, areas = sample()
    es[0]['area_id']='room'
    ds.append(dict(ds[0],id='another'))
    es.append(dict(es[0],device_id='another',entity_id='media_player.other'))
    items=media.snapshot(es, ds, areas, paired_cast='')['items']
    assert len(items)==3 and all(x['room']=='客厅' for x in items)


def test_authorized_directory_only(env, monkeypatch, tmp_path):
    file=tmp_path/'media.json'
    file.write_text(json.dumps(export()))
    file.chmod(0o600)
    monkeypatch.setenv('XIAOSHU_MEDIA_REGISTRY',str(file))
    env.inventory.return_value=evidence()
    assert env.client.get(PATH).status_code==403
    response=env.client.get(PATH,headers=admin(env)[1])
    rows=response.json()['entries']
    avr=[r for r in rows if 'Cast' in r['source']]
    assert len(avr)==1 and avr[0]['key']=='onkyo'
    assert '实时状态未确认' in avr[0]['status'] and avr[0]['checked_at']==123
    assert avr[0]['rooms']==['客厅']
    tv,box=sorted([r for r in rows if r.get('kind')=='media'],key=lambda x:x['name'])
    assert tv['name']=='Apple TV 3' and tv['rooms']==['房间待确认']
    assert box['rooms']==['客厅'] and '华为' in box['name']
    assert all('未读取' in x['status'] and '控制' not in x['capabilities'] for x in (tv,box))
    assert 'private' not in response.text and 'media_player' not in response.text
    env.control.assert_not_awaited()


@pytest.mark.parametrize('problem', ['missing','permissions','injection','room','future','bad_json','symlink'])
def test_bad_snapshot_leaves_existing_directory_unchanged(problem, tmp_path, monkeypatch):
    file=tmp_path/'media.json'
    data=export()
    if problem=='injection': data['items'][0]['profile']='private'
    if problem=='room': data['items'][0]['room']='private'
    if problem=='future': data['captured_at']=int(time.time())+7200
    file.write_text('{' if problem=='bad_json' else json.dumps(data))
    file.chmod(0o644 if problem=='permissions' else 0o600)
    if problem=='missing': file.unlink()
    if problem=='symlink':
        link=tmp_path/'link';link.symlink_to(file);file=link
    monkeypatch.setenv('XIAOSHU_MEDIA_REGISTRY',str(file))
    rows=[{'key':'onkyo','source':'eISCP'}]
    media.enrich(rows)
    assert rows==[{'key':'onkyo','source':'eISCP'}]


def test_export_command_strips_registry_details_and_conflicting_areas(tmp_path):
    import subprocess
    import sys

    es, ds, areas = sample()
    es.append(dict(es[1], entity_id='media_player.second', area_id='custom'))
    for kind, field, rows in [('device', 'devices', ds), ('entity', 'entities', es), ('area', 'areas', areas)]:
        (tmp_path / f'core.{kind}_registry').write_text(json.dumps({'data': {field: rows}}))
    raw = subprocess.check_output([sys.executable, '-IB', media.__file__], cwd=tmp_path)
    assert b'private' not in raw and b'media_player.' not in raw
    assert json.loads(raw)['items'] == [
        {'profile': 'apple_tv3', 'room': '房间待确认'},
        {'profile': 'huawei_box', 'room': '房间待确认'},
    ]
