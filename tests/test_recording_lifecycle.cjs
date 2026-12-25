// Offline regression against this checkout. Requires Playwright and sandboxed Chrome.
'use strict';
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { chromium } = require('playwright');
const origin = 'https://probe.invalid';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const assets = {};
for (const name of ['index.html', 'experience-ui.js', 'app.js']) {
  assets[name === 'index.html' ? '/' : `/static/${name}`] = readFileSync(join(__dirname, '..', 'web', name));
}

// Installed before the unmodified application boots. Retain counters, not audio.
function peripherals({rate, pending}) {
  const out = [], processors = [], tracks = [], timers = new Map(), queued = [];
  let frame = 0, nextTimer = 0, socket, deferred = pending;
  const now = () => frame * 4096000 / rate;
  const log = (kind, data = {}) => out.push({frame, kind, ...data});
  const control = (id, event = 'click') => {
    const el = document.getElementById(id);
    if (event === 'click') el.click();
    else el.dispatchEvent(new PointerEvent(event, {pointerId: 1, cancelable:true, bubbles:true}));
  };
  window.setInterval = (fn, period) => {
    const id = ++nextTimer;
    if (period === 1200) timers.set(id, {fn, next: now() + period, period});
    return id;
  };
  window.clearInterval = id => timers.delete(id);
  window.WebSocket = class {
    static OPEN = 1;
    constructor() { socket = this; this.readyState = 1; queueMicrotask(() => this.onopen()); }
    send(raw) {
      const msg = JSON.parse(raw);
      if (!msg.audio_b64) return log(msg.type);
      const wave = atob(msg.audio_b64);
      if (wave.slice(0,4) !== 'RIFF' || wave.slice(8,12) !== 'WAVE') throw Error('bad WAV');
      let negative = false;
      for (let i=45;i<wave.length;i+=2) if (wave.charCodeAt(i) >= 128) { negative=true; break; }
      log(msg.type, {samples:(wave.length-44)/2, negative});
    }
  };
  const receive = msg => socket.onmessage({data:JSON.stringify(msg)});
  function delay(stage, resolve) {
    if (deferred !== stage) return resolve();
    deferred = null; queued.push(resolve);
  }
  Object.defineProperty(navigator, 'mediaDevices', {value:{
    getUserMedia: () => new Promise(resolve => delay('mic', () => {
      const track = {live:true, stop() {if(this.live) log('release'); this.live=false;}};
      tracks.push(track); resolve({getTracks:()=>[track]});
    }))
  }});
  window.AudioContext = class {
    constructor() {this.sampleRate=rate; this.state=deferred==='resume' && tracks.length ? 'suspended':'running';}
    resume() {return new Promise(resolve => delay('resume', () => {this.state='running';resolve();}));}
    close() {this.state='closed';return Promise.resolve();}
    createMediaStreamSource() {return {connect(){}, disconnect(){}};}
    createScriptProcessor(n) {
      if (n !== 4096) throw Error('unexpected frame size');
      const proc = {connect(){}, disconnect(){this.detached=true;}};
      processors.push(proc); return proc;
    }
  };
  function feed(count, value, stale = false) {
    const buffer = new Float32Array(4096).fill(value);
    for(let i=0;i<count;i++) {
      ++frame;
      const proc=stale ? processors[0] : processors.at(-1);
      if (proc && (stale || !proc.detached)) proc.onaudioprocess({inputBuffer:{getChannelData:()=>buffer}});
      for (const t of timers.values()) if(now()>=t.next){t.next+=t.period;t.fn();}
    }
  }
  window.probe = {control, receive, out, feed, queued, processors, tracks, timers,
    closeSocket(){socket.readyState=3;socket.onclose();},
    state(){return {frame, events:out.slice(), live:tracks.filter(t=>t.live).length,
      procs:processors.filter(p=>!p.detached).length, timers:timers.size};}};
}

async function exercise({rate, kind, gap, resume, pending}) {
  const {control, receive, feed, queued, state, out, processors} = window.probe;
  const tick = async () => {for(let i=0;i<8;i++) await Promise.resolve();};
  const check = (ok, what) => {if(!ok) throw Error(`${kind}: ${what}`);};
  const speak = () => control('talkBtn');
  const hold = () => control('holdTalkBtn','pointerdown');
  const release = name => control('holdTalkBtn',name);
  const n = ms => Math.ceil(ms * rate / 4096000);
  check(out.some(x=>x.kind==='hello'), 'no socket');
  document.getElementById('autoStopVad').checked = !['manual','manual_limit'].includes(kind);
  if (['lock','remote_lock','member'].includes(kind)) {
    receive({type:'personal_access',enabled:true,history_token:'fixture',member_id:'child',expires_in_s:900});
    check(document.getElementById('personalLock').title==='结束个人对话','no lock precondition');
  }
  const held = ['hold','hold_limit','cancel','blur','lost','hold_early','other_pointer'].includes(kind);
  if (held) hold(); else speak();
  await tick();
  if (pending) check(queued.length===1, 'not deferred');
  else check(state().live===1 && state().procs===1, 'not recording');
  if (kind==='other_pointer') {
    feed(n(500),.1);
    window.dispatchEvent(new PointerEvent('pointerup', {pointerId: 2}));
    const before=state();
    release('pointerup');
    return {before,end:state()};
  }
  if (kind==='restart_pending') {
    control('stopBtn');
    speak();
    await tick();
    check(state().live===1 && state().procs===1,'second capture unavailable');
    queued.shift()();
    await tick();
    const before=state();
    feed(n(800),.1);
    speak();
    return {before,end:state()};
  }
  if (kind==='fork') {
    feed(n(800),.1); feed(gap,0);
    const prefix=state();
    if(resume) feed(n(600),.1);
    feed(n(1800),0);
    return {prefix, end:state(), last:n(800)+(resume?gap+n(600):0)};
  }
  if (kind==='quiet') {feed(n(1800),0); const before=state();control('stopBtn');return {before, end:state()};}
  if(kind.endsWith('_limit')) {feed(n(20000)+2,.1);return {end:state()};}
  if (['manual','hold'].includes(kind)) {
    feed(n(800),.1);feed(n(1600),0);const before=state();
    if(held) release('pointerup');else speak();
    feed(2,.1,true); return {before,end:state()};
  }
  if(!pending) feed(n(500),.1);
  const mark=out.length;
  switch(kind) {
    case 'stop': case 'restart': control('stopBtn');break;
    case 'stopped': receive({type:'stopped'});break;
    case 'lock': control('personalLock');check(out.at(-1)?.kind==='lock_member','lock not sent');break;
    case 'remote_lock': receive({type:'personal_access',enabled:false});break;
    case 'member': {
      const select=document.getElementById('memberSelect');select.add(new Option('B','fixture-B'));
      select.value='fixture-B';select.dispatchEvent(new Event('change'));
      check(out.some(x=>x.kind==='set_member'),'switch not sent');break;
    }
    case 'disconnect': window.probe.closeSocket();break;
    case 'hold_early': release('pointerup');break;
    case 'cancel': release('pointercancel');break;
    case 'lost': release('lostpointercapture');break;
    case 'blur': window.dispatchEvent(new Event('blur'));break;
    default:throw Error(kind);
  }
  const after=state();
  if(kind==='restart') {speak();await tick();check(processors.length===2,'second mic');}
  if(pending){queued.shift()();await tick();}
  const resolved=state();
  if(!pending) feed(1,-.2,true); // delayed callback, marked by a negative signal
  feed(n(800),.1);feed(n(1800),0);
  return {mark,after,resolved,end:state()};
}

async function main() {
  const browser=await chromium.launch({channel:'chrome',chromiumSandbox:true,headless:true});
  const results={app:sha(assets['/static/app.js']),chrome:browser.version(),pairs:[],checks:[]};
  try {
    async function run(args) {
      const ctx=await browser.newContext({offline:true,serviceWorkers:'block'});
      await ctx.route('**/*', route=> {
        const url=new URL(route.request().url());
        if(url.origin!==origin) return route.abort();
        const body=assets[url.pathname];
        if(!body) return route.fulfill({status:404,body:'{}'});
        return route.fulfill({body,contentType:url.pathname==='/'?'text/html; charset=utf-8':'text/javascript; charset=utf-8'});
      });
      const page=await ctx.newPage(), errors=[];
      try {
        page.on('pageerror',e=>errors.push(e.message));
        page.on('websocket',()=>errors.push('real websocket'));
        await page.addInitScript(peripherals,args);
        await page.goto(origin+'/',{waitUntil:'load',timeout:10000});
        const data=await page.evaluate(exercise,args);
        assert.deepEqual(errors,[],JSON.stringify({args,errors}));return data;
      }finally{await ctx.close();}
    }
    const count=(s,k)=>s.events.filter(e=>e.kind===k).length;
    const inactive=s=>!(s.live||s.procs||s.timers);
    const report=(name,pass,details={})=>results.checks.push({name,pass,...details});
    for (const rate of [16000,44100,48000]) {
      const frame=4096000/rate, threshold=Math.ceil(1150/frame);
      for(const gap of [threshold-1,threshold,threshold+1]) {
        const args={kind:'fork',rate,gap};
        const a=await run({...args,resume:false}), b=await run({...args,resume:true});
        assert.deepEqual(a.prefix,b.prefix,'prefix mismatch');
        assert.equal(a.prefix.frame,Math.ceil(800/frame)+gap);
        assert.equal(count(a.prefix,'audio_turn'),Number(gap>=threshold));
        const delays=[a,b].map(r=>{
          assert.equal(count(r.end,'release'),1);
          assert.equal(count(r.end,'audio_turn'),1);assert.ok(inactive(r.end));
          return (r.end.events.find(e=>e.kind==='audio_turn').frame-r.last)*frame;
        });
        assert.equal(Math.round(delays[0]/frame),threshold);
        assert.equal(delays[1]<0,gap>=threshold);
        if(gap<threshold) assert.equal(delays[0],delays[1]);
        const both=budget=>delays.every(t=>0<=t && t<=budget);
        results.pairs.push({rate,gap,ms:+(gap*frame).toFixed(2),delay:+delays[0].toFixed(2),
          cut:delays[1]<0,both1200:both(1200),both800:both(800)});
      }
    }
    for (const kind of ['quiet','manual','hold','auto_limit','manual_limit','hold_limit']) {
      const {before,end}=await run({rate:48000,kind});
      let pass=inactive(end) && count(end,'audio_turn')===(kind==='quiet'?0:1);
      if(before) pass &&= before.live===1 && !count(before,'audio_turn');
      if(kind.endsWith('_limit')) pass &&= end.events.find(e=>e.kind==='audio_turn')?.frame===Math.ceil(20000*48000/4096000);
      if(kind==='manual'||kind==='hold') pass &&= count(end,'audio_partial')===1;
      report(kind,pass);
    }
    for(const pending of [null,'mic','resume']) {
      for(const kind of ['stop','stopped','lock','remote_lock','member','disconnect',
                          ...(pending?['hold_early']:['cancel','blur','lost','restart'])]) {
        const {end,after,resolved,mark}=await run({rate:48000,kind,pending});
        const late=end.events.slice(mark).filter(e=>['interrupt','audio_turn','audio_partial'].includes(e.kind));
        const mixed=late.some(e=>e.negative);
        const pass=inactive(end) && inactive(after) && (!pending||inactive(resolved)) &&
          (kind==='restart'?(!mixed && late.map(e=>e.kind).join(',')==='interrupt,audio_partial,audio_turn'):late.length===0);
        report(`${pending||'active'}:${kind}`,pass,{late:late.map(e=>e.kind),mixed,liveAfter:after.live,liveResolved:resolved.live});
      }
    }
    for (const pending of [null,'mic','resume']) {
      const kind=pending?'restart_pending':'other_pointer';
      const {before,end}=await run({rate:48000,kind,pending});
      const pass=before.live===1 && before.procs===1 && before.timers===1 &&
        !count(before,'audio_turn') && count(end,'interrupt')===1 &&
        count(end,'audio_turn')===1 && inactive(end);
      report(`${pending||'hold'}:${kind}`,pass);
    }
    results.summary={prefixEqual:results.pairs.length,early:results.pairs.filter(x=>x.cut).length,
      both1200:results.pairs.filter(x=>x.both1200).length,both800:results.pairs.filter(x=>x.both800).length,
      passed:results.checks.filter(x=>x.pass).length,total:results.checks.length,
      failures:results.checks.filter(x=>!x.pass).map(x=>x.name)};
    console.log(JSON.stringify(results,null,2));
    if(results.summary.failures.length) process.exitCode=1;
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=2;});
