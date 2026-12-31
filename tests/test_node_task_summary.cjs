// Offline parent dashboard: real UI code, synthetic grant and HTTP replies only.
'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {chromium} = require('playwright');
const asset = file => readFileSync(join(__dirname, '..', 'web', file), 'utf8');
const html = asset('index.html').replace(/<script[^>]*><\/script>/g, '').replace(/<link [^>]+>/g, '');
// Replace only the startup connection in this in-memory copy. No test hook in shipped JS.
const ui = asset('app.js').replace(/  connectWs\(\);\s*\}\)\(\);\s*$/, `
  membersCache = ['dad', 'mom'].map(member_id => ({member_id, role: 'parent'}));
  advSelectedMemberId = 'dad'; advancedUnlockToken = 'fixture';
  window.fixture = {refreshNodeTasks, lockAdvancedConfig, selectAdvTargetMember};
})();`);
assert.notEqual(ui, asset('app.js'));

async function main() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  try {
    const page = await browser.newPage({offline:true, serviceWorkers:'block', viewport:{width:375,height:812}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => route.request().url() === 'https://fixture.invalid/'
      ? route.fulfill({body:html, contentType:'text/html; charset=utf-8'}) : route.abort());
    await page.goto('https://fixture.invalid/');
    await page.evaluate(() => {
      window.calls = [];
      window.fetch = async (url, options) => {
        if (!url.startsWith('/api/parent/node_tasks?')) return new Response('{}', {status:403});
        calls.push([url, options.method || 'GET', options.headers.get('X-Advanced-Token')]);
        const {status, body, hold} = window.reply;
        if (hold) await new Promise(resolve => { window.resume = resolve; });
        if (!status) throw Error('offline');
        return new Response(JSON.stringify(body), {status});
      };
      window.WebSocket = class { constructor() {throw Error('unexpected socket');} };
    });
    await page.addScriptTag({content:ui});
    assert.deepEqual(errors, []);
    const empty = {ok:true, active_sessions:[], online_presence:[], recent_plans:[], checked_at:1000};
    const refresh = (body, status=200) => page.evaluate(async reply => {
      window.reply = reply;
      const before = calls.length;
      await fixture.refreshNodeTasks();
      if (calls.length !== before + 1) throw Error('expected one read');
      return document.getElementById('nodeTasksList').textContent;
    }, {status,body});
    const beats = times => times.map(last_heartbeat_at => ({project:'<img src=x>', last_heartbeat_at}));
    const text = await refresh({...empty, online_presence:beats([1000,940,939,1001,null,'990'])});
    assert.match(text, /60 秒内 2 条/);
    assert.match(text, /超过 60 秒 1 条/);
    assert.match(text, /时间未确认 3 条/);
    assert.match(text, /不代表.*完成/);
    assert.doesNotMatch(text, /在线 Agent|运行中/);
    assert.equal(await page.locator('#nodeTasksList img').count(), 0);
    assert.match(await refresh({...empty,checked_at:null,online_presence:beats([999])}), /时间未确认 1 条/);
    await page.evaluate(body => {
      window.reply = {body,status:200};
      document.getElementById('refreshNodeTasksBtn').click();
    }, empty);
    await page.waitForFunction(() => document.getElementById('nodeTasksList').textContent.includes('本页暂无记录'),
                               null, {timeout:3000});
    assert.equal(await page.evaluate(()=>calls.length), 3);
    const hidden = await refresh({...empty,plans_available:false,recent_plans:[{title:'PRIVATE'}]});
    assert.match(hidden, /本页暂无记录.*计划归属未核实/);
    assert.doesNotMatch(hidden, /PRIVATE|近期计划 0/);
    assert.match(await refresh({...empty,online_presence:[null]}), /不完整/);
    assert.match(await refresh({...empty,online_presence:beats([0,-1,1.1,1000000000000])}), /时间未确认 4 条/);
    assert.match(await refresh({...empty,active_sessions:[{project:'demo'}]}), /未结束会话 1/);
    assert.match(await refresh({ok:true}), /不完整/);
    const error = await refresh({ok:false,error:'PRIVATE'});
    assert.match(error, /来源暂不可用/);
    assert.doesNotMatch(error, /PRIVATE|暂无记录/);
    assert.match(await refresh({},403), /授权/);
    assert.match(await refresh({},0), /网络异常/);
    assert.deepEqual(await page.evaluate(()=>calls[0]), ['/api/parent/node_tasks?member_id=dad&limit=8','GET','fixture']);
    const start = () => page.evaluate(body => {
      window.reply = {body,status:200,hold:true};
      window.pending = fixture.refreshNodeTasks();
    }, {...empty,active_sessions:[{project:'OLD'}]});
    const finish = () => page.evaluate(async () => {
      resume(); await pending;
      return document.getElementById('nodeTasksList').textContent;
    });
    await start();
    assert.equal(await refresh(empty), await finish());
    await refresh({...empty,active_sessions:[{project:'OLD'}]});
    await page.evaluate(()=>fixture.selectAdvTargetMember('mom'));
    assert.equal(await page.locator('#nodeTasksList').textContent(), '');
    await start();
    await page.evaluate(()=>fixture.lockAdvancedConfig());
    assert.equal(await finish(), '');
    assert.deepEqual(errors, []);
    console.log('PASS: task freshness, empty/error, stale replies, member change and relock');
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
