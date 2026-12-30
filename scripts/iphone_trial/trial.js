const byId = id => document.getElementById(id);
const scenes = {
  recent:'核对示例关联码并模拟批准，查看一次近期声明。心跳不代表任务完成。',
  missing:'通道可用，但没有近期声明。试试看，这和断开连接有什么不同？',
  offline:'心跳通道已断开。关闭状态窗口后，仍可查看原来的任务历史。',
};
let grant = null, scene, reference, approved, used;
const clearPanels = window.setupHomeOperations(() => grant);
const root = '/api/parent/freehand/';

async function fixture(url, options) {
  if (!grant || options.headers['X-Advanced-Token'] !== grant) return {status:403};
  const reply = data => ({ok:true, status:200, json:async () => data});
  const now = Math.floor(Date.now()/1000);
  if (options.method === 'GET') {
    if (url === root+'heartbeat/binding' && scene !== 'offline') {
      return reply({reference, member:'示例家长'});
    }
    if (url === root+'sessions') {
      return reply({sessions:[{id:'demo',project:'书房',title:'整理照片'}],can_send:false});
    }
    if (url === root+'sessions/demo?before=0') {
      return reply({activity:'unknown',turns:1,updated:now-900,before:0,messages:[
        {role:'user',text:'帮我整理周末的照片。'},
        {role:'assistant',text:'**合成历史**\n已列出待分类的照片，尚未移动文件。\n这条记录不依赖心跳通道。'},
      ]});
    }
  }
  if (options.method === 'POST' && url === root+'heartbeat' && approved && !used &&
      scene !== 'offline' && JSON.parse(options.body).reference === reference) {
    used = true;
    approved = false;
    return reply({checked_at:now, heartbeat:scene === 'recent' ? now-30 : null});
  }
  return {status:503,ok:false}; // Never delegate to a network transport.
}

function reset() {
  grant = scene = reference = null;
  approved = used = false;
  clearPanels();
  byId('approve').hidden = true;
  byId('hint').textContent = '';
  byId('controls').hidden = true;
  byId('welcome').hidden = false;
}
function choose(id) {
  clearPanels();
  scene = id;
  approved = used = false;
  reference = Array.from(crypto.getRandomValues(new Uint8Array(32)),
    byte => byte.toString(16).padStart(2,'0')).join('');
  byId('hint').textContent = scenes[id];
  for (const key of Object.keys(scenes)) byId(key).setAttribute('aria-pressed', String(id === key));
}
if (typeof byId('hbDialog').showModal === 'function') {
  byId('fhDialog').prepend(byId('taskActions').content);
  byId('hbStatus').before(byId('nodeActions').content);
  byId('hbRead').before(byId('approve'));
  const open = byId('hbOpen').onclick;
  byId('hbOpen').onclick = async () => {
    approved = false;
    byId('approve').hidden = true;
    const current = reference;
    await open();
    if (!grant || current !== reference || !byId('hbDialog').open || byId('hbRead').hidden) return;
    byId('hbRead').disabled = true;
    if (used) byId('hbStatus').textContent = '本次已查询。请关闭并重新选择情景。';
    else {
      byId('hbStatus').textContent = '示例家长 · 下方是模拟关联码。此处代替独立操作员确认，不用发送给任何人。';
      byId('approve').hidden = false;
    }
  };
  byId('approve').onclick = () => {
    if (!grant || used || byId('hbRef').textContent !== reference || !byId('hbDialog').open) return;
    approved = true;
    byId('approve').hidden = true;
    byId('hbRead').disabled = false;
    byId('hbStatus').textContent = '本次模拟批准仅限一次查询，不会访问真实节点。';
  };
  for (const id of Object.keys(scenes)) byId(id).onclick = () => choose(id);
  for (const id of ['lock','taskLock','nodeLock']) byId(id).onclick = reset;
  window.addEventListener('pagehide', reset);
  document.addEventListener('visibilitychange', () => { if (document.hidden) reset(); });
  byId('start').onclick = () => {
    grant = Symbol('synthetic');
    choose('recent');
    byId('welcome').hidden = true;
    byId('controls').hidden = false;
  };
  reset();
  byId('unsupported').hidden = true;
  byId('start').disabled = false;
}
