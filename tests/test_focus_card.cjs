// Offline desktop/phone UI. No sockets or service, only synthetic task events.
'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {chromium} = require('playwright');
const asset = file => readFileSync(join(__dirname, '..', 'web', file), 'utf8');
const html = asset('index.html').replace(/<script[^>]*><\/script>/g, '').replace(/<link [^>]+>/g, '');
const ui = asset('app.js').replace(/  connectWs\(\);\s*\}\)\(\);\s*$/, `
  advancedUnlockToken = 'fixture';
  window.lock = lockAdvancedConfig;
  connectWs();
})();`);
assert.notEqual(ui, asset('app.js'));

async function main() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  try {
    for (const width of [320,375,390,430,1280]) {
      const page = await browser.newPage({offline:true, serviceWorkers:'block', hasTouch:true,
        viewport:{width,height:width === 320 ? 568 : 812}});
      page.setDefaultTimeout(3500);
      const errors = [];
      page.on('pageerror', e => errors.push(e.message));
      await page.route('**/*', r => r.request().url() === 'https://fixture.invalid/'
        ? r.fulfill({body:html, contentType:'text/html; charset=utf-8'}) : r.abort());
      await page.goto('https://fixture.invalid/');
      for (const file of ['styles.css', 'experience-ui.css']) await page.addStyleTag({content:asset(file)});
      await page.evaluate(() => {
        window.turns = [];
        window.WebSocket = class {
          static OPEN = 1;
          constructor() { this.readyState = 1; window.socket = this; }
          send(s) { turns.push(JSON.parse(s)); }
        };
        window.reply = (turn_id, text = '自关注后有新记录。会话空闲，还不能确认任务是否完成。') => {
          const card = {kind:'task_focus',title:'我关注的任务',
            points:['会话空闲','最近记录 · 12月31日 09:21','最终结果 · 尚未确认']};
          socket.onmessage({data:JSON.stringify({type:'assistant_text',decision:'freehand_sessions',
            route:'local', phase:'direct', turn_id, text, card})});
        };
      });
      await page.addScriptTag({content:ui});
      await page.evaluate(dark => {
        if (dark) document.body.dataset.theme = 'aurora';
        reply(1);
      }, width === 375);
      const button = page.getByRole('button',{name:'再查一次',exact:true});
      await button.waitFor();
      const bounds = await button.boundingBox();
      assert.ok(bounds.height >= 44 && bounds.x >= 0 && bounds.x + bounds.width <= width);
      assert.ok(await page.locator('#visualCard').evaluate(el => el.scrollWidth <= el.clientWidth));
      await button.tap();
      assert.deepEqual(await page.evaluate(() => turns.filter(t => t.type === 'text_turn')),
        [{type:'text_turn',text:'再查这项任务的进度',advanced_token:'fixture'}]);
      assert.equal(await button.count(),0);
      assert.doesNotMatch(await page.locator('body').textContent(), /自关注后有新记录|09:21/);
      await page.evaluate(() => reply(2, '上次查询后未见新记录。'));
      assert.equal(await button.count(),1);
      await page.evaluate(() => {
        window.machine = (scope, turn_id) => socket.onmessage({data:JSON.stringify({type:'assistant_text',
          decision:'compute_center',route:'local',phase:'direct',turn_id,text:'主工作站 CPU 占用 18%',
          card:{kind:'compute_status',scope,title:'家庭计算中心',points:['主工作站 CPU 占用 18%',
            'Windows 工作站 CPU 占用 73%（7 秒前）','关注后有新记录，结果未确认','AB 可达 · 本地模型接口可达']}})});
        machine('overview',3);
      });
      assert.ok(await page.locator('#visualCard').evaluate(el => el.scrollWidth <= el.clientWidth));
      await button.tap();
      assert.equal(await page.evaluate(() => turns.at(-1).text), '家庭计算中心');
      await page.evaluate(() => machine('windows',4));
      await button.tap();
      assert.equal(await page.evaluate(() => turns.at(-1).text), 'Windows 工作站在线吗？');
      await page.evaluate(() => {
        socket.onmessage({data:JSON.stringify({type:'assistant_text', decision:'freehand_sessions',
          route:'local', phase:'direct', turn_id:5, text:'演示：执行结束，实验目标未通过。',
          card:{kind:'task_focus',title:'任务结果 · 演示',points:['会话空闲','自关注后未见新记录',
            '执行结束 · 实验目标未通过','执行方报告已完成','没有可核对的测试结果','没有本人验收记录']}})});
      });
      assert.ok(await page.locator('#visualCard').evaluate(el => el.scrollWidth <= el.clientWidth));
      await button.tap();
      assert.equal(await page.evaluate(() => turns.at(-1).text), '再查这项任务的进度');
      assert.doesNotMatch(await page.locator('body').textContent(), /实验目标未通过|执行方报告已完成/);
      await page.evaluate(() => machine('action',6));
      assert.equal(await button.count(),0);
      await page.evaluate(() => { lock(); reply(7, '迟到的任务回复'); machine('overview',8); });
      assert.doesNotMatch(await page.locator('body').textContent(), /迟到的任务回复|上次查询后未见新记录|09:21|CPU 占用 18%/);
      assert.equal(await button.count(),0);
      assert.deepEqual(errors, []);
      await page.close();
    }
    console.log('PASS: result, focus and compute cards, tap once, no history clone, relock at 320/375/390/430/1280');
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode=1; });
