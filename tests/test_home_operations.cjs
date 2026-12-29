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
    for (const width of [390,1280]) {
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
      await page.close();
      console.log(`${width}px: safe rendering, confirmation and lock cleanup passed`);
    }
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
