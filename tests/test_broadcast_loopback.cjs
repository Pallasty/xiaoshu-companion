// Two independent Chrome contexts against an ephemeral FastAPI household. No live service.
'use strict';
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {mkdtempSync, rmSync} = require('node:fs');
const {tmpdir} = require('node:os');
const {join} = require('node:path');
const server = `
import socket, uvicorn, io, wave
from unittest.mock import AsyncMock
from server import app as api
from server.ab_bridge import AbStatus
api.RUNTIME.ab.get_status = AsyncMock(return_value=AbStatus(True,'demo'))
api.RUNTIME.router.check_fast_llm_health = AsyncMock(return_value=True)
api.RUNTIME.freehand_sessions.sessions = lambda: []
buffer = io.BytesIO()
with wave.open(buffer,'wb') as wav:
    wav.setparams((1,2,16000,0,'NONE','NONE'))
    wav.writeframes(bytes(6400))
api.RUNTIME.tts.synthesize = AsyncMock(return_value=(buffer.getvalue(),1))
sock = socket.socket()
sock.bind(('127.0.0.1',0))
sock.listen()
print(sock.getsockname()[1],flush=True)
uvicorn.Server(uvicorn.Config(api.app, lifespan='off', log_level='error')).run(sockets=[sock])
`;
async function main() {
  const tmp = mkdtempSync(join(tmpdir(),'xs-broadcast-'));
  const py = process.env.XIAOSHU_TEST_PYTHON || '/4TNVMe3/xiaoshu-companion-runtime/venv/bin/python';
  const app = spawn(py,['-B','-c',server],{cwd:join(__dirname,'..'),stdio:['ignore','pipe','inherit'],
    env:{HOME:tmp,PATH:'/usr/bin:/bin',XIAOSHU_RUNTIME_DIR:tmp,XIAOSHU_SKIP_WARMUP:'1',XIAOSHU_DEFAULT_MEMBER_ID:'dad',
      XIAOSHU_ONKYO_HOST:'127.0.0.1',XIAOSHU_AB_CLI_BIN:'/bin/false',XIAOSHU_AB_HTTP_URL:'http://127.0.0.1:1'}});
  let browser;
  try {
    const [port] = await once(app.stdout,'data',{signal:AbortSignal.timeout(20000)});
    assert.match(port.toString().trim(),/^\d+$/);
    const base='http://127.0.0.1:'+port.toString().trim();
    browser=await chromium.launch({channel:'chrome',chromiumSandbox:true});
    async function terminal(room,width) {
      const page=await browser.newPage({viewport:{width,height:820},serviceWorkers:'block'});
      page.setDefaultTimeout(6000);
      await page.route('**/*', route=>{
        const url=new URL(route.request().url());
        const allowed=/^\/(?:$|static\/|api\/household\/broadcast|api\/parent\/advanced\/(setup_passcode|unlock))/;
        return url.origin===base && allowed.test(url.pathname) ? route.continue() : route.fulfill({status:404,body:'{}'});
      });
      await page.addInitScript(()=>localStorage.setItem('xiaoshu_member_id','dad'));
      await page.goto(base+'/?kind='+(width===390?'phone':'desktop')+'&room='+room);
      await page.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
      return page;
    }
    const parent=await terminal('study',1280), pad=await terminal('kitchen',390);
    parent.on('dialog',dialog=>dialog.accept());
    await parent.evaluate(()=>{
      document.querySelector('#advancedSetupCode1').value=document.querySelector('#advancedSetupCode2').value='128456';
      document.querySelector('#advancedSetupForm').requestSubmit();
    });
    await parent.waitForFunction(()=>!document.querySelector('#advancedConfigPanel').classList.contains('hidden'));
    async function send(room,message) {
      await parent.evaluate(({room,message})=>{
        document.querySelector('#broadcastRoom').value=room;
        document.querySelector('#broadcastInput').value=message;
        document.querySelector('#broadcastSend').click();
      },{room,message});
    }
    await send('kitchen','测试一');
    await pad.waitForFunction(()=>document.querySelector('#broadcastText').textContent==='测试一');
    await parent.waitForFunction(()=>document.querySelector('#broadcastResult').textContent==='已显示 1');
    assert.equal(await parent.locator('#broadcastText').textContent(),'');
    await pad.evaluate(()=>{
      document.querySelector('#advancedPasscodeInput').value='128456';
      document.querySelector('#advancedPasscodeForm').requestSubmit();
    });
    await pad.waitForFunction(()=>!document.querySelector('#advancedConfigPanel').classList.contains('hidden'));
    const chunks=[], ended=[];
    for (const [page,label] of [[parent,'desktop'],[pad,'phone']]) {
      // Count protocol events only; never keep audio or tokens.
      await page.evaluate(()=>{
        window.receipts=[];
        const send=WebSocket.prototype.send;
        WebSocket.prototype.send=function(data){
          const type=JSON.parse(data).type;
          if(type.startsWith('playback_')) window.receipts.push(type);
          return send.call(this,data);
        };
      });
      const cdp=await page.context().newCDPSession(page);
      await cdp.send('Network.enable');
      cdp.on('Network.webSocketFrameReceived',({response})=>{
        const frame=JSON.parse(response.payloadData);
        if(frame.type==='audio_chunk') chunks.push(label);
        if(frame.type==='turn_done') ended.push(label);
      });
    }
    await pad.evaluate(()=>document.querySelector('#relayReceive').click());
    await pad.waitForFunction(()=>document.querySelector('#relayStatus').textContent.includes('接力码'));
    const code=(await pad.locator('#relayStatus').textContent()).match(/[a-f0-9]{10}/)[0];
    await parent.evaluate(code=>{
      document.querySelector('#relayCode').value=code;
      document.querySelector('#relayPair').click();
    },code);
    await parent.waitForFunction(()=>document.querySelector('#relayStatus').textContent.includes('已配对'));
    await parent.evaluate(()=>{
      const input=document.querySelector('#textInput');
      input.value='检查 Freehand 任务进度'; input.form.requestSubmit();
    });
    await parent.waitForFunction(()=>document.querySelector('#relayStatus').textContent.includes('已交接'));
    await pad.waitForFunction(()=>document.body.textContent.includes('Freehand 可见 0 个会话') && window.receipts.includes('playback_ended'));
    assert.deepEqual(ended.sort(),['desktop','phone']);
    assert.ok(chunks.length>0 && chunks.every(label=>label==='phone'));
    assert.deepEqual(await parent.evaluate(()=>window.receipts),[]);
    console.log('Paired Chrome clients: independent unlock, one destination, phone-only audio and playback receipt passed');
    await pad.evaluate(()=>{const mode=document.querySelector('#broadcastMode');mode.value='muted';mode.dispatchEvent(new Event('change'));});
    await pad.reload();
    await pad.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
    await send('','测试二');
    await parent.waitForFunction(()=>document.querySelector('#broadcastResult').textContent.includes('已跳过 1'));
    assert.equal(await parent.locator('#broadcastText').textContent(),'测试二');
    assert.equal(await pad.locator('#broadcastText').textContent(),'');
    console.log('Two Chrome clients: admin send, room isolation, displayed receipt, DND after reconnect and skip count passed');
  } finally {
    if(browser) await browser.close();
    if(app.exitCode===null) {app.kill(); await once(app,'exit',{signal:AbortSignal.timeout(5000)});}
    rmSync(tmp,{recursive:true,force:true});
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
