// Real page, with a synthetic socket and controllable local speech completion.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {join} = require('node:path');
const {chromium} = require('playwright');
async function run() {
  const browser = await chromium.launch({channel:'chrome', chromiumSandbox:true});
  try {
    const page = await browser.newPage({viewport:{width:390,height:820}, offline:true});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      const file = url.pathname === '/' ? 'index.html' : url.pathname.match(/^\/static\/([a-z.-]+\.(js|css))$/)?.[1];
      const path = file && join(__dirname,'../web',file);
      if (url.origin !== 'https://probe.invalid' || !path || !fs.existsSync(path)) return route.abort();
      return route.fulfill({path});
    });
    await page.addInitScript(() => {
      window.out = []; window.spoken = [];
      window.WebSocket = class {
        static OPEN = 1;
        constructor(){this.readyState=1; window.socket=this; queueMicrotask(()=>this.onopen());}
        send(raw){out.push(JSON.parse(raw));}
      };
      window.SpeechSynthesisUtterance = class {constructor(text){this.text=text;}};
      Object.defineProperty(window, 'speechSynthesis', {value:{
        getVoices:()=>[{lang:'zh-CN',localService:false},{lang:'zh-CN',localService:true}],
        speak:u=>spoken.push(u), cancel(){}
      }});
      window.receive=(id)=>socket.onmessage({data:JSON.stringify({type:'household_broadcast',
        message:'<img src=x>开饭啦', broadcast_id:id, category:'meal_ready'})});
    });
    await page.goto('https://probe.invalid/');
    const result=await page.evaluate(()=>{
      const mode = document.querySelector('#broadcastMode');
      const change = value => {mode.value=value; mode.dispatchEvent(new Event('change'));};
      receive('a'); receive('a');
      const banner=document.querySelector('#broadcastNotice');
      const visible=!banner.hidden && !banner.querySelector('img') && banner.textContent.includes('<img');
      change('speech'); receive('b'); receive('b');
      spoken[0].onend();
      receive('c'); const stale=spoken[1].onend;
      document.querySelector('#stopBtn').click(); stale();
      change('muted'); receive('d');
      change('speech'); speechSynthesis.getVoices=()=>[{lang:'zh-CN',localService:false}]; receive('e');
      change('muted');
      return {visible, voices:spoken.map(u=>u.voice.localService), statuses:out.filter(e=>e.type==='broadcast_receipt').map(e=>e.status)};
    });
    assert.deepEqual(result,{visible:true,voices:[true,true],statuses:['displayed','played','aborted','muted','displayed']});
    await page.reload();
    assert.equal(await page.evaluate(()=>out.find(e=>e.type==='hello').broadcast_muted),true);
    assert.deepEqual(errors,[]);
    console.log('Chrome: text, duplicate, local playback, interruption, DND, remote voice exclusion and reload passed');
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
