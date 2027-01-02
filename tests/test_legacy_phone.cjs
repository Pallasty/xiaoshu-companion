// Synthetic old service only. Override one desktop response, never any phone asset.
'use strict';
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const input = require('node:readline').createInterface({input:process.stdin})[Symbol.asyncIterator]();
const [base,asset,sid] = process.argv.slice(2);
async function run() {
  assert.match(base,/^http:\/\/127\.0\.0\.1:\d+$/);
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  const changes = [], errors = [];
  try {
    async function terminal(phone) {
      const page = await browser.newPage({serviceWorkers:'block',hasTouch:true,
        userAgent:phone?'Mozilla/5.0 (iPhone; CPU iPhone OS 15_7 like Mac OS X) Mobile Safari/604.1':undefined,
        viewport:{width:phone?375:1280,height:760}});
      page.setDefaultTimeout(5000);
      page.on('pageerror',e=>errors.push(e.message));
      await page.addInitScript(()=>localStorage.setItem('xiaoshu_member_id','dad'));
      await page.route('**/*', route=>{
        const u = new URL(route.request().url()), p = u.pathname;
        if (u.origin!==base) return route.abort();
        if (!phone && p==='/static/home-operations.js') return route.fulfill({path:asset,contentType:'text/javascript'});
        if (p==='/api/parent/freehand/focus' && !phone) {
          changes.push(route.request().postDataJSON()); return route.continue();
        }
        if (/^\/api\/parent\/(freehand|node_tasks)/.test(p)) errors.push('unexpected task request');
        return /^\/(?:$|static\/|api\/household\/members$|api\/parent\/advanced\/(?:status|unlock|lock|setup_passcode)$)/.test(p)
          ? route.continue() : route.fulfill({status:404,body:'{}'});
      });
      await page.goto(base+'/');
      await page.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
      const response = page.waitForResponse(r=>r.url().endsWith(phone?'/unlock':'/setup_passcode'));
      await page.evaluate(mobile=>{
        const el=id=>document.getElementById(id);
        if (mobile) el('advancedPasscodeInput').value = '128456';
        else el('advancedSetupCode1').value = el('advancedSetupCode2').value = '128456';
        el(mobile?'advancedPasscodeForm':'advancedSetupForm').requestSubmit();
      },phone);
      assert.ok((await response).ok());
      await page.waitForFunction(()=>!document.querySelector('#advancedConfigPanel').classList.contains('hidden'));
      return page;
    }
    const desk=await terminal(false), phone=await terminal(true);
    assert.equal(await phone.locator('#singleWork').count(),0);
    const linux = process.argv[5] === 'linux';
    if (linux) {
      await desk.close();
      console.log('ready'); assert.equal((await input.next()).value,'focused');
    }
    const box=desk.locator('#singleWork'), field=box.locator('input'), button=box.locator('button');
    if (!linux) {
      await desk.evaluate(()=>{
        for (const id of ['parentToggle','advancedTabBtn']) document.getElementById(id).click();
        document.querySelector('#advancedCategories [data-select=tasks]').click();
      });
      await box.locator('summary').tap();
      await field.fill('https://fixture.invalid/#'+sid); await button.tap();
      assert.deepEqual(changes,[]);
      await field.fill(sid);
      desk.once('dialog',d=>d.dismiss()); await button.tap();
      assert.deepEqual(changes,[]);
      desk.once('dialog',d=>d.accept()); await button.tap();
      await box.getByText(/已关注。/).waitFor();
    }
    const ask = async expected => {
      await phone.evaluate(()=>{
        const text=document.getElementById('textInput');
        text.value='我关注的任务进度如何？'; text.form.requestSubmit();
      });
      await phone.waitForFunction(s=>document.querySelector('#botBubble').textContent.includes(s),expected);
      assert.doesNotMatch(await phone.locator('#botBubble').textContent(), /abcdef|HIDDEN|\/demo/);
    };
    await ask('自关注后未见新记录');
    console.log('selected'); assert.equal((await input.next()).value,'changed');
    await ask('自关注后有新记录');
    if (linux) {
      console.log('stop'); assert.equal((await input.next()).value,'cancelled');
    } else {
      desk.once('dialog',d=>d.accept()); await button.tap();
      await box.getByText(/已取消这次关注/).waitFor();
    }
    await ask('没有有效的关注任务');
    assert.deepEqual(changes,linux?[]:[{sid},{clear:sid}]);
    assert.deepEqual(errors,[]);
    console.log('complete');
  } finally { await browser.close(); process.stdin.destroy(); }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
