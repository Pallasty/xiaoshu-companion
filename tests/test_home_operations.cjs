// Run against static checkout; no real token, daemon, device or external fetch.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const asset = name => fs.readFileSync(path.join(__dirname, '..', 'web', name), 'utf8');
const html = asset('index.html').replace(/<script[^>]*><\/script>/g, '').replace(/<link [^>]+>/g, '');
async function main() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  try {
    for (const width of [320,375,390,430,1280]) {
      const page = await browser.newPage({viewport:{width,height:820}});
      page.setDefaultTimeout(3500);
      await page.route('**/*', route => route.abort());
      await page.setContent(html);
      for(const name of ['styles.css', 'experience-ui.css', 'home-operations.css']) await page.addStyleTag({content:asset(name)});
      await page.addScriptTag({content:asset('home-operations.js')});
      await page.evaluate(() => {
        window.confirmed = false;
        window.calls = [];
        window.confirm = () => window.confirmed;
        window.fetch = async (url, options) => {
          if (options.headers['X-Advanced-Token'] !== 'fixture') throw Error('grant');
          window.calls.push(url);
          const data = url.endsWith('rehearsal') ? {result:'simulated'} : url.endsWith('sessions') ? {sessions:[{id:'fixture',project:'demo', title:'进度'}],can_send:true}
            : url.endsWith('prepare') ? {ticket:'stub',reference:'abcdef012345'} : url.endsWith('message') ? {result:'queued'}
            : {activity:'running',turns:2,updated:123,before:0,messages:[
              {role:'user',text:'<img src="x">'},
              {role:'assistant',text:'## 进度\n**完成**\n```js\nlet i = 0;\n```\n|状态|结果|\n|---|---|\n|测试|通过|'}]};
          return {ok:true,status:200,json:async()=>data};
        };
        window.clearOps = window.setupHomeOperations(()=> 'fixture');
        document.getElementById('fhOpen').click();
      });
      await page.locator('#fhLog table').waitFor();
      assert.equal(await page.locator('#fhLog img').count(),0);
      assert.equal(await page.locator('#fhLog strong').textContent(),'完成');
      assert.match(await page.locator('#fhLog pre').textContent(),/let i/);
      assert.equal(await page.locator('#fhDialog').evaluate(n=>n.scrollWidth<=n.clientWidth+1),true);
      await page.locator('#fhInput').fill('回报状态');
      await page.locator('#fhSend').click();
      assert.equal(await page.evaluate(()=>window.calls.filter(u=>u.endsWith('message')).length),0);
      await page.evaluate(()=>{window.confirmed=true;});
      await page.locator('#fhSend').click();
      assert.equal(await page.evaluate(()=>window.calls.filter(u=>u.endsWith('message')).length),1);
      await page.evaluate(()=>window.clearOps());
      assert.equal(await page.locator('#fhLog').textContent(),'');
      assert.equal(await page.locator('#fhDialog').isVisible(),false);
      await page.evaluate(() => {
        const previous = window.fetch;
        window.outcome = 'completed'; window.seq = 5;
        window.checks = [];
        window.calls = [];
        window.fetch = async (url, options) => {
          if (url.includes('/receipts/')) {
            if (options.method !== 'GET') throw Error('not a read');
            window.checks.push(url);
            if (window.delay) await new Promise(resolve=>{window.resume=resolve;});
            return {ok:true,json:async()=>({state:window.outcome,sequence:window.seq,delivery:'not_sent',
              verified:window.outcome==='completed' && !window.unverified,
              source:window.originOverride || (['verification_failed','completed'].includes(window.outcome)?'verifier':
                ['queued','accepted'].includes(window.outcome)?'queue':'worker'),
              simulated:true,operation:url.endsWith('latest')?'a'.repeat(64):undefined})};
          }
          if (url.includes('/freehand/') && url.endsWith('/rehearsal/prepare')) return {ok:true,json:async()=>({operation:'b'.repeat(64),ticket:'stub'})};
          if (window.drop && url.includes('/freehand/') && url.endsWith('/rehearsal')) {window.calls.push(url); throw Error('lost');}
          if (url.endsWith('sessions')) return {ok:true, json:async()=>({sessions:[{id:'demo', project:'test', title:'模拟'}], can_send:false, can_rehearse:true})};
          return previous(url, options);
        };
        window.confirmed = false;
        document.getElementById('fhOpen').click();
      });
      await page.locator('#fhLog table').waitFor();
      assert.match(await page.locator('#fhSend').textContent(), /不会投递/);
      await page.locator('#fhReceipt').waitFor();
      assert.match(await page.locator('#fhOutcome').textContent(), /模拟执行完成/);
      assert.match(await page.locator('#fhEvidence').textContent(), /会话最近登记.*独立核验端/);
      await page.evaluate(()=>{window.unverified=true;});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /未确认/);
      await page.evaluate(()=>{window.unverified=false;window.originOverride='worker';});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /未确认/);
      await page.evaluate(()=>{window.originOverride=null;});
      assert.equal(await page.locator('#fhDialog').evaluate(n=>n.scrollWidth<=n.clientWidth+1),true);
      assert.equal(await page.locator('#fhReceipt').evaluate(n=>n.scrollWidth<=n.clientWidth+1),true);
      await page.locator('#fhInput').fill('演练测试');
      await page.locator('#fhSend').click();
      assert.equal(await page.evaluate(()=>window.calls.some(u=>u.endsWith('/rehearsal'))),false);
      await page.evaluate(async () => {
        window.confirmed = true; window.outcome='queued'; window.seq=2;
        const b = document.getElementById('fhSend');
        await Promise.all([b.onclick(), b.onclick()]);
      });
      assert.match(await page.locator('#fhNote').textContent(), /未向会话发送/);
      assert.equal(await page.evaluate(()=>window.calls.some(u=>u.includes('/message'))),false);
      assert.equal(await page.evaluate(()=>window.calls.filter(u=>u.endsWith('/rehearsal')).length),1);
      assert.match(await page.locator('#fhOutcome').textContent(), /模拟排队中/);
      assert.match(await page.locator('#fhEvidence').textContent(), /本次操作/);
      await page.evaluate(()=>{window.outcome='accepted';window.seq=1;});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /未确认/);
      await page.evaluate(()=>{window.outcome='started';window.seq=3;});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /模拟执行中/);
      await page.evaluate(()=>{window.outcome='awaiting_verification';window.seq=4;});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /结果待核验/);
      await page.evaluate(()=>{window.outcome='verification_failed';window.seq=5;});
      await page.locator('#fhCheck').click();
      assert.match(await page.locator('#fhOutcome').textContent(), /核验不通过/);
      assert.equal(await page.evaluate(()=>window.calls.filter(u=>u.endsWith('/rehearsal')).length),1);
      await page.evaluate(async()=>{window.drop=true;window.outcome='failed';window.seq=4;
        await document.getElementById('fhSend').onclick();});
      assert.match(await page.locator('#fhOutcome').textContent(), /模拟执行失败/);
      assert.equal(await page.evaluate(()=>window.checks.slice(3).every(url=>url.endsWith('b'.repeat(64)))),true);
      assert.equal(await page.evaluate(()=>window.calls.filter(u=>u.endsWith('/rehearsal')).length),2);
      await page.evaluate(()=>{window.delay=true; window.pending=document.getElementById('fhCheck').onclick();});
      await page.waitForFunction(()=>!!window.resume);
      await page.evaluate(async()=>{window.clearOps();window.resume();await window.pending;window.calls=[];window.drop=false;});
      assert.equal(await page.locator('#fhReceipt').isVisible(),false);
      assert.equal(await page.locator('#fhOutcome').textContent(),'');
      const report = await page.evaluate(async () => {
        const button = document.getElementById('routerRehearsal');
        button.hidden = false;
        window.confirm = text => { window.lastPrompt = text; return window.confirmed; };
        window.confirmed = false;
        await button.onclick();
        const canceled = window.calls.filter(url => url.endsWith('rehearsal')).length;
        window.confirmed = true;
        await Promise.all([button.onclick(), button.onclick()]);
        const result = document.getElementById('routerResult').textContent;
        window.confirm = () => { window.clearOps(); return true; };
        await button.onclick();
        return [canceled, result, window.calls.filter(url => url.endsWith('rehearsal')).length,
          window.calls.some(url => url.includes('/router/reboot')), document.getElementById('routerResult').textContent];
      });
      assert.deepEqual(report, [0, '演练完成，未重启路由器', 1, false, '']);
      assert.match(await page.evaluate(() => window.lastPrompt), /abcdef012345.*\n.*独立本机/);
      await page.evaluate(() => {
        window.fetch = async url => url.endsWith('/binding')
          ? {ok:true,json:async()=>({independent:true,member:'dad',reference:'a'.repeat(64)})}
          : {ok:false,status:503};
        document.getElementById('fhOpen').click();
      });
      await page.locator('#fhBinding').waitFor();
      assert.match(await page.locator('#fhBinding').textContent(), /dad.*a{64}/);
      assert.equal(await page.locator('#fhSend').isDisabled(), true);
      assert.equal(await page.locator('#fhDialog').evaluate(n=>n.scrollWidth<=n.clientWidth+1), true);
      await page.evaluate(()=>window.clearOps());
      assert.equal(await page.locator('#fhBinding').textContent(), '');
      await page.evaluate(() => {
        window.reads = 0;
        window.fetch = async (url, options) => {
          if (url.endsWith('/binding')) return {ok:true,json:async()=>({independent:true,heartbeat_only:true,member:'dad',reference:'a'.repeat(64)})};
          if (!url.endsWith('/heartbeat')) return {ok:false,status:503};
          if (options.method !== 'POST' || JSON.parse(options.body).reference !== 'a'.repeat(64)) throw Error('scope');
          window.reads++;
          if (window.reads === 2) await new Promise(resolve=>{window.late=resolve;});
          return {ok:true,json:async()=>({heartbeat:100,checked_at:130})};
        };
        document.getElementById('fhOpen').click();
      });
      const read = page.locator('#fhHeartbeat');
      await read.waitFor();
      assert.equal(await page.evaluate(()=>window.reads), 0);
      await read.click();
      await page.waitForFunction(()=>document.getElementById('fhStatus').textContent.includes('30 秒前'));
      assert.equal(await read.isDisabled(), true);
      assert.equal(await page.locator('#fhSend').isDisabled(), true);
      await page.locator('#fhRefresh').click();
      await read.click();
      await page.waitForFunction(()=>!!window.late);
      await page.evaluate(()=>{window.clearOps();window.late();});
      assert.equal(await page.locator('#fhStatus').textContent(), '');
      assert.equal(await read.isVisible(), false);
      await page.evaluate(() => {
        window.attempts = [];
        document.getElementById('hbOpen').hidden = false;
        window.fetch = async (url, opts) => {
          window.attempts.push(url);
          if (url.endsWith('/heartbeat/binding')) {
            if (window.offline) return {ok:false,status:503};
            return {ok:true,json:async()=>({member:'dad',reference:'b'.repeat(64)})};
          }
          if (url.endsWith('/heartbeat')) {
            if (opts.method !== 'POST' || JSON.parse(opts.body).reference !== 'b'.repeat(64)) throw Error('binding');
            if (window.hold) await new Promise(resolve=>{window.releaseBeat=resolve;});
            return {ok:true,json:async()=>({checked_at:100,heartbeat:null})};
          }
          if (url.endsWith('/sessions')) return {ok:true,json:async()=>({sessions:[],can_send:false})};
          throw Error('unrelated call');
        };
        document.getElementById('hbOpen').click();
      });
      await page.locator('#hbRead').waitFor();
      assert.deepEqual(await page.evaluate(()=>window.attempts), ['/api/parent/freehand/heartbeat/binding']);
      assert.equal(await page.locator('#hbDialog').evaluate(n=>n.scrollWidth<=n.clientWidth+1),true);
      await page.locator('#hbRead').click();
      await page.waitForFunction(()=>document.getElementById('hbStatus').textContent.includes('未知'));
      assert.equal(await page.locator('#hbRead').isDisabled(),true);
      await page.locator('#hbClose').click();
      assert.equal(await page.locator('#hbRef').textContent(),'');
      await page.evaluate(()=>{window.offline=true;document.getElementById('hbOpen').click();});
      await page.waitForFunction(()=>document.getElementById('hbStatus').textContent.includes('未连接'));
      assert.equal(await page.locator('#hbRead').isVisible(),false);
      await page.keyboard.press('Escape');
      await page.evaluate(()=>document.getElementById('fhOpen').click());
      await page.waitForFunction(()=>document.getElementById('fhStatus').textContent.includes('暂无'));
      await page.locator('#fhClose').click();
      await page.evaluate(()=>{window.offline=false;window.hold=true;document.getElementById('hbOpen').click();});
      await page.locator('#hbRead').click();
      await page.waitForFunction(()=>!!window.releaseBeat);
      await page.evaluate(()=>{window.clearOps();window.releaseBeat();});
      assert.equal(await page.locator('#hbDialog').isVisible(),false);
      assert.equal(await page.locator('#hbRef').textContent(),'');
      assert.equal(await page.locator('#hbStatus').textContent(),'');
      await page.close();
      console.log(`${width}px: safe rendering, confirmation and lock cleanup passed`);
    }
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
