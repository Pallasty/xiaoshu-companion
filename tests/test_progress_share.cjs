// Two isolated Chrome contexts. Only synthetic bindings cross the test pipe.
'use strict';
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const input = require('node:readline').createInterface({input:process.stdin})[Symbol.asyncIterator]();
const current = require('./current_work_fixture.cjs');
const codex = process.argv[3] === 'codex';
const live = process.argv[3] === 'live';
const work = live || process.argv[3] === 'work';
const direct = codex || work;
const paired = direct || process.argv[3].startsWith('paired');
const handoff = (!direct && paired) || process.argv[3].startsWith('handoff');
const base = process.argv[2], native = direct || handoff || ['native','timed'].includes(process.argv[3]);
let historyOrList = 0;
async function run() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true,
    args:work ? ['--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'] : []});
  const errors = [];
  try {
    async function terminal(phone) {
      const page = await browser.newPage({viewport:{width:phone?375:1280,height:740}, hasTouch:true, serviceWorkers:'block'});
      page.on('pageerror', err => errors.push(err.message));
      page.setDefaultTimeout(5500);
      if ((handoff || direct) && !phone) await page.addInitScript(({origin,paired,codex,work}) => {
        const observer = new MutationObserver(() => {
          if (!document.documentElement) return;
          if (!codex && !work) document.documentElement.dataset.freehandOrigin = origin;
          if (paired) document.documentElement.dataset.desktopPair = codex ? 'codex' : work ? 'work' : '1';
          observer.disconnect();
        });
        observer.observe(document, {childList:true});
      }, {origin:current.origin, paired, codex, work});
      if (work) await page.routeWebSocket('**/*', socket => {
        if (socket.url() === base.replace('http:', 'ws:') + '/ws/companion') socket.connectToServer();
        else { errors.push('unexpected socket'); socket.close(); }
      });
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
    if (live) {
      assert.equal(await desk.locator('#singleWork').count(),0);
      assert.equal(await phone.locator('#singleWork').count(),0);
      const changes = [];
      phone.on('request', req=>{
        if (req.method() !== 'GET' && /agent_policy|role_workflows|member_policies/.test(req.url())) changes.push('write');
      });
      const help = phone.locator('#taskPermissionHelp');
      await help.locator('summary').tap();
      for (const [category, target] of [['models','#policyAllowNodeTasksCheck'],['roles','#roleWorkflowRole']]) {
        await help.locator('button').nth(category==='models'?0:1).tap();
        await phone.locator(`#advancedCategories [data-select=${category}][aria-pressed=true]`).waitFor();
        assert.ok(await phone.locator(target).isVisible());
        await phone.locator('#advancedCategories [data-select=tasks]').tap();
      }
      assert.deepEqual(changes,[]);
      assert.equal(historyOrList,0);
      await phone.locator('#checkWorkFocus').tap();
      await phone.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('刷新列表不会自动关注'));
      await phone.locator('#parentToggle').tap();
    }
    if (paired) {
      if (direct) assert.equal(await desk.locator('#openCurrentWork').count(),0);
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
      // Exercise the direct form first, before the original list-based offer.
      const direct = desk.locator('#singleWork');
      await direct.locator('summary').tap();
      await direct.locator('input').fill('20261227-111111-abcdef');
      desk.once('dialog', d=>d.accept());
      await direct.locator('button').tap();
      await direct.getByText(/已关注。/).waitFor();
      await tap(phone,'checkWorkFocus');
      await phone.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('已关注一项工作'));
      await tap(phone,'parentToggle');
      desk.once('dialog', d=>d.accept());
      await direct.locator('button').tap();
      await direct.getByText(/已取消这次关注/).waitFor();
      await tap(phone,'checkWorkFocus');
      await phone.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('关注已取消'));
      await tap(phone,'parentToggle');
      assert.equal(historyOrList, 0);
      await direct.locator('summary').tap();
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
    const ask = async (expected, question='我关注的任务怎么样了？') => {
      await phone.evaluate(q=>{
        const text = document.getElementById('textInput');
        text.value=q; text.form.requestSubmit();
      },question);
      await phone.waitForFunction(s=>document.querySelector('#botBubble').textContent.includes(s),expected);
    };
    await ask('不可用');
    if (work) assert.ok(await phone.locator('#sharePhoneask').isHidden());
    console.log(digits[1]+digits[2]);
    assert.equal((await input.next()).value,'approved');
    await tap(phone,'sharePhonecheck');
    await phone.waitForFunction(()=>document.querySelector('#sharePhoneNote').textContent.includes('已分享'));
    if (live) {
      await tap(phone,'checkWorkFocus');
      await phone.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('已关注一项工作'));
      await tap(phone,'parentToggle');
    }
    let projection;
    if (work) {
      await tap(phone,'sharePhoneask');
      await phone.locator('#parentDrawer').waitFor({state:'hidden'});
      await phone.locator('#visualCard[data-kind=task_focus]').waitFor({state:'visible'});
      async function readCard() {
        const card = await phone.locator('#visualCard').textContent();
        assert.match(card, /小舒研发 · 工作进度/);
        assert.doesNotMatch(card, /work-|HIDDEN|abcdef|\/demo/);
        const state = card.match(/会话运行中|会话空闲|运行状态未确认/)[0];
        const stamp = card.match(/\d{2}月\d{2}日 \d{2}:\d{2}/)[0];
        return state + '|' + stamp;
      }
      projection = await readCard();
      if (live) {
        const change = async () => (await phone.locator('#botBubble').textContent()).match(/未见新记录|有新记录|无法判断/)[0];
        const initial = await change();
        await ask('小舒研发：','小舒，我们正在开发的小舒项目怎么样了？');
        projection = JSON.stringify([projection, await readCard(), initial, await change()]);
      } else {
        const state = projection.split('|')[0];
        await ask('小舒研发：','小舒，我们正在开发的小舒项目怎么样了？');
        await ask('上次查询后未见新记录','刚才那个任务有新进展吗？');
        await ask('最近记录是','最近是什么时候更新的？');
        await ask('上次查询后未见新记录','现在还在运行吗？');
        assert.ok((await phone.locator('#botBubble').textContent()).includes(state === '会话空闲' ? '空闲' : state));
        await ask('无法确认是否卡住或需要你操作','需要我做什么吗？');
        await ask('没有可核对的测试结果','测试通过了吗？');
        await ask('上次查询后未见新记录','那现在呢？');
      }
      await tap(phone,'parentToggle');
    } else if (codex) {
      await ask('另一种工具','我关注的 Freehand 任务怎么样了？');
      await ask('正在等你确认','Codex 那项工作怎么样了？');
      await ask('正在等你回复','需要我回复吗？');
      await ask('还不能确认是否做完了','做完了吗？');
      const card = await phone.locator('#visualCard').textContent();
      assert.match(card, /Codex.*空闲/s);
      assert.doesNotMatch(card, /HIDDEN|01900000|codex-|\/demo/);
    } else await ask('有新记录');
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
    if (live) {
      const category = await phone.locator('#turnDiagnosticsRefresh').evaluate(el => el.closest('[data-category]').dataset.category);
      await phone.locator(`#advancedCategories [data-select="${category}"]`).tap();
      await phone.locator('#turnDiagnosticsSection > summary').tap();
      await phone.locator('#turnDiagnosticsRefresh').tap();
      await phone.waitForFunction(()=>document.querySelector('#turnDiagnosticsList').textContent.includes('已读取进度'));
      const summary = await phone.locator('#turnDiagnosticsList').textContent();
      assert.match(summary,/未找到关注/);
      assert.match(summary,/关注有效/);
      assert.match(summary,/本次读取不可用/);
      assert.doesNotMatch(summary,/小舒研发|work-|abcdef|我关注的任务怎么样了/);
    }
    assert.deepEqual(errors, []);
    if (work) {
      assert.ok(await phone.locator('#sharePhoneask').isHidden());
      console.log(projection);
      assert.equal((await input.next()).value,'checked');
    }
    console.log('complete');
  } finally { await browser.close(); process.stdin.destroy(); }
}
run().catch(err=>{console.error(err);process.exitCode=1;});
