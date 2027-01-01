// Optional local compatibility run: unmodified installed static JS, isolated fake origins and data.
'use strict';
const {chromium} = require('playwright');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const assert = require('node:assert/strict');
const desk = 'https://desktop.invalid', source = 'https://freehand.invalid';
const sid = '20261227-111111-abcdef';
const fake = {id:sid, title:'Fixture B', updated:1700000000, asked:1700000000, interactive:true, cwd:null};
const group = {path:null, name:'Demo', count:1, sessions:[fake]};
async function exercise(context, root, parent, existing) {
    const requests = [];
    context.setDefaultTimeout(4000);
    await context.route('**/*', async route => {
      const req = route.request(), {origin,pathname:p} = new URL(req.url());
      const reply = json=>route.fulfill({json});
      const html = body=>route.fulfill({contentType:'text/html',body,
        headers:origin === source ? {'Content-Security-Policy':"default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'"} : {}});
      if (!existing && origin === desk) {
        if (p === '/') return html(`<!doctype html><html data-freehand-origin="${source}"><body><section id="sharePhone"></section>
          <script src="/desk.js"></script><script>setupCurrentHandoff(()=> 'synthetic',()=> 'desktop')</script></body></html>`);
        if (p === '/desk.js') return route.fulfill({path:join(__dirname,'../web/current-handoff.js')});
        if (p === '/api/parent/freehand/current') { requests.push(req.postDataJSON()); return reply({queued:true}); }
      }
      if (origin !== source || req.method() !== 'GET') return route.abort();
      if (p === '/') return html(readFileSync(join(root,'index.html'),'utf8').replace('</body>',
        `<script src="/xs.js" data-companion-origin="${parent}"></script></body>`));
      if (p === '/xs.js') return route.fulfill({path:join(__dirname,'../scripts/freehand_current.js')});
      if (/^\/[a-z0-9-]+\.(js|css|svg)$/.test(p)) return route.fulfill({path:join(root,p.slice(1))});
      if (p === '/api/draft-recovery') return reply({sessions:[],unavailable:0});
      if (p === '/api/state') return reply({cwd:null, no_project:group, projects:[], pinned:[], models:[], sessions:[fake]});
      if (p === `/api/sessions/${sid}`) return reply({asset_ticket:'fixture',history:[],seq:1,state:{...fake,project:null}});
      if (p.endsWith('/events')) return route.fulfill({contentType:'text/event-stream',body:': demo\n\n'});
      return reply({models:[], values:{},commands:[]});
    });
    const page = existing || await context.newPage();
    if (existing) page.on('request',r=>{
      if (r.url() === parent+'/api/parent/freehand/current') requests.push(r.postDataJSON());
    });
    else await page.goto(desk);
    await page.bringToFront();
    const opened = page.waitForEvent('popup');
    await page.locator('#openCurrentWork').click();
    const work = await opened;
    await work.bringToFront();
    await work.locator('.row').filter({hasText:'Fixture B'}).first().click();
    await work.locator('.row.current[aria-current=page]').first().waitFor({state:'attached'});
    await work.locator('#xsHandOver').click();
    await work.getByText('请到本机助手核对，尚未分享。').waitFor();
    assert.deepEqual(requests,[{sid}]);
    await work.close();
    await page.bringToFront();
}
module.exports = exercise;
async function check(browser, root) {
  const context = await browser.newContext({serviceWorkers:'block'});
  try {
    await exercise(context,root,desk,null);
    console.log('PASS installed static Freehand page: selected synthetic session, SID-only handoff');
  } finally { await context.close(); }
}
if (require.main === module) (async()=>{
  assert.ok(process.argv.length > 2);
  const browser=await chromium.launch({channel:'chrome', chromiumSandbox:true});
  try { for (const root of process.argv.slice(2)) await check(browser, root); }
  finally { await browser.close(); }
})().catch(e=>{console.error(e); process.exitCode=1;});
