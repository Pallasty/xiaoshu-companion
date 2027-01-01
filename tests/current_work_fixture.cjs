// Contract fixture for two installed classic Freehand script variants. No real server or sessions.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const origin = 'https://freehand.invalid';
const current = '20261227-111111-abcdef';
module.exports.origin = origin;
module.exports.exercise = async (page, parent, legacy) => {
  const packets = [];
  page.on('request', r => {
    if (r.url() === parent + '/api/parent/freehand/current') packets.push(r.postDataJSON());
  });
  await page.context().route('**/*', route => {
    const u = new URL(route.request().url());
    if (u.origin !== origin) return route.abort();
    if (u.pathname === '/adapter.js') return route.fulfill({path:join(__dirname,'../scripts/freehand_current.js'),contentType:'text/javascript'});
    if (u.pathname !== '/') return route.abort();
    return route.fulfill({contentType:'text/html',body:`<!doctype html><meta charset=utf-8>
      <div class="row current" aria-current="page">HIDDEN TITLE</div><div>HIDDEN TEXT</div>
      <script>const view = {session:'${current}'}; ${legacy ? '' : 'let historyRequest=null;'}
      history.replaceState(null,'','/?private=HIDDEN#20261227-130000-bbbbbb');</script>
      <script src="/adapter.js" data-companion-origin="${parent}"></script>`});
  });
  await page.bringToFront();
  const opened = page.waitForEvent('popup');
  await page.locator('#openCurrentWork').tap();
  const work = await opened;
  work.setDefaultTimeout(4000);
  await work.bringToFront();
  const button = work.locator('#xsHandOver');
  await button.tap();
  await work.getByText('请等当前任务打开后再试。').waitFor();
  await work.evaluate(() => { history.replaceState(null,'','#'+view.session); });
  if (!legacy) {
    await work.evaluate(() => { historyRequest={id:'other'}; });
    await button.tap();
    assert.ok(await button.isEnabled());
    await work.evaluate(()=>{historyRequest=null;});
  }
  await button.evaluate(b => b.click());
  assert.ok(await button.isEnabled());
  assert.deepEqual(packets, []);
  await button.tap();
  await work.getByText('请到本机助手核对，尚未分享。').waitFor();
  assert.deepEqual(packets, [{sid:current}]);
  await work.close();
  await page.bringToFront();
};
