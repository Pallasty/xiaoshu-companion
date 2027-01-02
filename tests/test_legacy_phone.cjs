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
    const ask = async (phone, expected) => {
      await phone.evaluate(()=>{
        const text=document.getElementById('textInput');
        text.value='我关注的任务进度如何？'; text.form.requestSubmit();
      });
      await phone.waitForFunction(s=>document.querySelector('#botBubble').textContent.includes(s),expected);
      assert.doesNotMatch(await phone.locator('#botBubble').textContent(), /abcdef|HIDDEN|\/demo/);
    };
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
        if (phone && ['/api/household/members/dad/agent_policy','/api/parent/advanced/role_workflows',
                      '/api/parent/advanced/terminal_access'].includes(p)) {
          if (route.request().method() !== 'GET') errors.push('unexpected settings write');
          return route.continue();
        }
        if (/^\/api\/parent\/(freehand|node_tasks)/.test(p)) errors.push('unexpected task request');
        return /^\/(?:$|static\/|api\/household\/members$|api\/parent\/advanced\/(?:status|unlock|lock|setup_passcode)$)/.test(p)
          ? route.continue() : route.fulfill({status:404,body:'{}'});
      });
      await page.goto(base+'/');
      await page.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
      if (phone) await ask(page, '在成员权限和角色工作流中允许节点任务');
      const response = page.waitForResponse(r=>r.url().endsWith(phone?'/unlock':'/setup_passcode'));
      if (phone) {
        await page.locator('#parentToggle').tap();
        await page.locator('#advancedTabBtn').tap();
        await page.locator('#advancedConfigToggleBtn').tap();
        await page.locator('#advancedPasscodeInput').fill('128456');
        await page.locator('#advancedPasscodeForm [type=submit]').tap();
      } else {
        await page.evaluate(()=>{
          const el=id=>document.getElementById(id);
          el('advancedSetupCode1').value = el('advancedSetupCode2').value = '128456';
          el('advancedSetupForm').requestSubmit();
        });
      }
      assert.ok((await response).ok());
      await page.waitForFunction(()=>!document.querySelector('#advancedConfigPanel').classList.contains('hidden'));
      return page;
    }
    const desk=await terminal(false), phone=await terminal(true);
    assert.equal(await phone.locator('#singleWork').count(),0);
    await phone.locator('#advancedCategories [data-select=models]').tap();
    await phone.waitForFunction(()=>document.querySelector('#agentPolicyStatusLine').textContent.includes('已配置'));
    assert.equal(await phone.locator('#advTargetMemberSelect').inputValue(),'dad');
    const member = phone.getByLabel('允许通过对话查询电脑端正在推进的任务');
    await member.scrollIntoViewIfNeeded();
    assert.ok(await member.isVisible() && await member.isChecked() && await member.isEnabled());
    await phone.locator('#advancedCategories [data-select=roles]').tap();
    const task = phone.getByLabel('电脑节点任务',{exact:true});
    await task.scrollIntoViewIfNeeded();
    assert.equal(await phone.locator('#roleWorkflowRole').inputValue(),'parent');
    assert.equal(await phone.locator('#roleWorkflowType').inputValue(),'parent_assistant');
    assert.ok(await task.isVisible() && await task.isChecked() && await task.isEnabled());
    await phone.getByText(/当前浏览器是个人终端/).waitFor();
    await phone.locator('#parentDrawerCloseBtn').tap();
    await ask(phone, '没有有效的关注任务');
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
    await ask(phone, '自关注后未见新记录');
    console.log('selected'); assert.equal((await input.next()).value,'changed');
    await ask(phone, '自关注后有新记录');
    if (linux) {
      console.log('stop'); assert.equal((await input.next()).value,'cancelled');
    } else {
      desk.once('dialog',d=>d.accept()); await button.tap();
      await box.getByText(/已取消这次关注/).waitFor();
    }
    await ask(phone, '没有有效的关注任务');
    assert.deepEqual(changes,linux?[]:[{sid},{clear:sid}]);
    assert.deepEqual(errors,[]);
    console.log('complete');
  } finally { await browser.close(); process.stdin.destroy(); }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
