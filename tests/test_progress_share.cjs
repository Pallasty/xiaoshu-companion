// Two isolated Chrome contexts. Only synthetic bindings cross the test pipe.
'use strict';
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const input = require('node:readline').createInterface({input:process.stdin})[Symbol.asyncIterator]();
const current = require('./current_work_fixture.cjs');
const paired = process.argv[3].startsWith('paired');
const handoff = paired || process.argv[3].startsWith('handoff');
const base = process.argv[2], native = handoff || ['native','timed'].includes(process.argv[3]);
let historyOrList = 0;
async function run() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  const errors = [];
  try {
    async function terminal(phone) {
      const page = await browser.newPage({viewport:{width:phone?375:1280,height:740}, hasTouch:true, serviceWorkers:'block'});
      page.on('pageerror', err => errors.push(err.message));
      page.setDefaultTimeout(5500);
      if (handoff && !phone) await page.addInitScript(({origin,paired}) => {
        const observer = new MutationObserver(() => {
          if (!document.documentElement) return;
          document.documentElement.dataset.freehandOrigin = origin;
          if (paired) document.documentElement.dataset.desktopPair = '1';
          observer.disconnect();
        });
        observer.observe(document, {childList:true});
      }, {origin:current.origin, paired});
      await page.route('**/*', route => {
        const u = new URL(route.request().url());
        if (u.pathname.startsWith('/api/parent/freehand/sessions') || (paired && u.pathname.endsWith('/binding'))) historyOrList++;
        const allowed = /^\/(?:$|static\/|api\/household\/members|api\/parent\/(?:advanced\/|freehand\/))/;
        return u.origin===base && allowed.test(u.pathname) ? route.continue() : route.fulfill({status:404,body:'{}'});
      });
      await page.addInitScript(mobile => {
        localStorage.setItem('xiaoshu_member_id','dad');
        if (mobile) { delete HTMLDialogElement.prototype.close; delete HTMLDialogElement.prototype.showModal; }
      }, phone);
      await page.goto(base + (native && !phone ? '/?room=study' : '/?kind='+(phone?'phone':'desktop')+'&room=study'));
      await page.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
      const response = page.waitForResponse(r => r.url().endsWith(phone?'/unlock':'/setup_passcode'));
      await page.evaluate(mobile => {
        const el = id=>document.getElementById(id);
        if (mobile) el('advancedPasscodeInput').value = '128456';
        else el('advancedSetupCode1').value = el('advancedSetupCode2').value = '128456';
        el(mobile?'advancedPasscodeForm':'advancedSetupForm').requestSubmit();
      }, phone);
      const token = (await (await response).json()).advanced_token;
      assert.ok(token);
      await page.waitForFunction(()=>!document.querySelector('#advancedConfigPanel').classList.contains('hidden'));
      await page.evaluate(()=>{
        for (const id of ['parentToggle','advancedTabBtn']) document.getElementById(id).click();
        document.querySelector('#advancedCategories [data-select=tasks]').click();
      });
      return {page,token};
    }
    const {page:desk,token} = await terminal(false);
    const {page:phone,token:phoneToken} = await terminal(true);
    assert.ok(token !== phoneToken);
    if (paired) {
      console.log('PAIR');
      assert.equal((await input.next()).value,'link');
      await desk.locator('#pairDesktop').tap();
      const message = desk.getByText(/电脑关联码 [0-9]{3} [0-9]{3}/);
      await message.waitFor();
      const digits = (await message.textContent()).match(/(\d{3}) (\d{3})/);
      console.log(digits[1]+digits[2]);
    } else {
      const reference = await desk.evaluate(async t => (await (await fetch('/api/parent/freehand/binding',
        {headers:{'X-Advanced-Token':t}})).json()).reference, token);
      assert.match(reference,/^[0-9a-f]{64}$/);
      console.log(reference);
    }
    if (handoff) {
      assert.equal((await input.next()).value,'listening');
      if (process.env.XS_TEST_STATIC_WEB) {
        const exercise = require('./test_freehand_source.cjs');
        await exercise(desk.context(),process.env.XS_TEST_STATIC_WEB,base,desk);
      } else await current.exercise(desk, base, process.argv[3] === 'handoff-timed');
    }
    assert.equal((await input.next()).value,'desktop');
    const tap = (page,id) => page.locator('#'+id).tap();
    if (native) {
      await tap(desk,'sharePhonestart');
      await desk.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('请用自己的手机'));
    } else {
      await tap(desk,'fhOpen');
      await tap(desk,'fhFocus');
      await tap(desk,'shareDeskoffer');
      await desk.getByText('请用自己的手机',{exact:false}).first().waitFor();
    }
    await tap(phone,'sharePhonejoin');
    await phone.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('核对码'));
    const note = await phone.locator('#sharePhoneNote').textContent();
    assert.doesNotMatch(note,/abcdef|HIDDEN|\/demo|[a-f0-9]{64}/);
    const digits = note.match(/(\d{3}) (\d{3})/);
    assert.ok(digits);
    const ask = async expected => {
      await phone.evaluate(()=>{
        const text = document.getElementById('textInput');
        text.value='我关注的任务怎么样了？'; text.form.requestSubmit();
      });
      await phone.waitForFunction(s=>document.querySelector('#botBubble').textContent.includes(s),expected);
    };
    await ask('不可用');
    console.log(digits[1]+digits[2]);
    assert.equal((await input.next()).value,'approved');
    await tap(phone,'sharePhonecheck');
    await phone.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('已分享'));
    await ask('有新记录');
    await phone.locator('#visualCard[data-kind=task_focus]').waitFor({state:'attached'});
    if (process.argv[3].endsWith('timed')) {
      console.log('waiting');
      assert.equal((await input.next()).value,'changed');
      await ask('上次查询后有新记录');
      console.log('updated');
      assert.equal((await input.next()).value,'stopped');
      await tap(phone,'sharePhonecheck');
      await phone.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('没有可用'));
    } else {
      await tap(phone,'sharePhonestop');
      await phone.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('已结束'));
    }
    assert.equal(await phone.locator('#visualCard[data-kind=task_focus]').count(),0);
    await ask('不可用');
    const prefix = native ? 'sharePhone' : 'shareDesk';
    await tap(desk,prefix+'check');
    await desk.waitForFunction(p=>document.getElementById(p+'Note').textContent.includes('没有可用'), prefix);
    if (native) assert.equal(historyOrList, 0);
    assert.deepEqual(errors, []);
    console.log('complete');
  } finally { await browser.close(); process.stdin.destroy(); }
}
run().catch(err=>{console.error(err);process.exitCode=1;});
