// Two independent Chrome contexts against an ephemeral FastAPI household. No live service.
'use strict';
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {mkdtempSync, rmSync, mkdirSync, writeFileSync, utimesSync} = require('node:fs');
const {tmpdir} = require('node:os');
const {join} = require('node:path');
const w3 = process.env.XIAOSHU_TEST_W3 === '1';
const server = `
import socket, uvicorn, io, wave
from unittest.mock import AsyncMock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading, pathlib, os, json
class FixtureHA(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        if self.path!='/api/states/light.study' or self.headers.get('Authorization')!='Bearer fake':
            self.send_error(403)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"entity_id":"light.study","state":"on"}')
ha=ThreadingHTTPServer(('127.0.0.1',0),FixtureHA)
threading.Thread(target=ha.serve_forever,daemon=True).start()
config=pathlib.Path.home()/'synthetic.json'
config.write_text(json.dumps(dict(url='http://127.0.0.1:'+str(ha.server_port),token='fake',
  entities=[dict(entity_id='light.study',room='study',name='台灯',aliases=['阅读灯'])])))
config.chmod(0o600)
os.environ['XIAOSHU_HA_READ_CONFIG']=str(config)
registry=pathlib.Path.home()/'media.json'
registry.write_text(json.dumps(dict(captured_at=1700000000,items=[
  dict(profile='apple_tv3',room='房间待确认'),dict(profile='huawei_box',room='客厅'),
  dict(profile='onkyo_cast',room='房间待确认')])))
registry.chmod(0o600)
os.environ['XIAOSHU_MEDIA_REGISTRY']=str(registry)
nodes=pathlib.Path.home()/'nodes.json'
nodes.write_text(json.dumps(dict(local=dict(host='demo-local'),windows=dict(host='demo-win',ab_node='win-label',management_ip='192.168.2.18',addresses=['10.1.2.3','192.168.2.3']),
                                 automation=dict(host='demo-ha'),laptop={},iphone6s={})))
nodes.chmod(0o600)
os.environ['XIAOSHU_NODE_REGISTRY']=str(nodes)
os.environ['XIAOSHU_WINDOWS_SNAPSHOT']=str(nodes.with_name('windows-snapshot.json'))
if os.getenv('XIAOSHU_TEST_W3')=='1':
    os.environ['XIAOSHU_WINDOWS_NODE']='/run/w3/windows-node.json'
    os.environ['XIAOSHU_WINDOWS_BINDING']='1'*32
from server import app as api
api.node_directory._cpu = lambda: 'CPU 18%'
api.node_directory._resources = lambda: ['内存可用 4 GiB']
api.node_directory._proxy_status = AsyncMock(return_value='隧道与代理可达，授权映射 0 项')
from server.ab_bridge import AbStatus
api.RUNTIME.ab.get_status = AsyncMock(return_value=AbStatus(True,'demo'))
api.RUNTIME.router.check_fast_llm_health = AsyncMock(return_value=True)
from server.freehand_sessions import FreehandSessions
api.RUNTIME.freehand_sessions = FreehandSessions(pathlib.Path.home(), {'/demo'})
from server.task_focus import TaskFocus
from server.task_results import Sample
class DemoFocus(TaskFocus):
    def set(self, member, info):
        sample = None
        if info['id'] == '20261227-120000-bbbbbb':
            export = json.loads(pathlib.Path('tests/fixtures/task_result_demo.json').read_text())
            sample = Sample(info['id'], info['updated'], **export)
        super().set(member, info, sample=sample)
api.RUNTIME.freehand_sessions.focus = DemoFocus()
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
  const privateRoot=w3?mkdtempSync(join(tmpdir(),'xs-w3-')):null;
  const view=w3?join(privateRoot,'view'):null;
  const args=['-B','-c',server];
  if(w3){
    mkdirSync(view,{mode:0o700});
    writeFileSync(join(view,'windows-node.json'),'{}',{mode:0o600});
    writeFileSync(join(privateRoot,'observer.key'),'synthetic',{mode:0o600});
    const uv=join(process.env.HOME,'.local/share/uv');
    args.unshift('--die-with-parent','--new-session','--unshare-user','--disable-userns',
      '--unshare-pid','--cap-drop','ALL','--ro-bind','/','/','--proc','/proc','--dev','/dev',
      '--tmpfs','/run','--tmpfs','/tmp','--tmpfs','/home','--ro-bind',uv,uv,
      '--bind',tmp,tmp,'--ro-bind',view,'/run/w3',py);
  }
  const app = spawn(w3?'/usr/bin/bwrap':py,args,{cwd:join(__dirname,'..'),stdio:['ignore','pipe','inherit'],
    env:{...(w3?{XIAOSHU_WINDOWS_PRIVATE_ROOT:privateRoot}:{}),HOME:tmp,XIAOSHU_TEST_W3:w3?'1':'0',PATH:'/usr/bin:/bin',XIAOSHU_RUNTIME_DIR:tmp,XIAOSHU_SKIP_WARMUP:'1',XIAOSHU_DEFAULT_MEMBER_ID:'dad',
      XIAOSHU_ONKYO_HOST:'127.0.0.1',XIAOSHU_AB_CLI_BIN:'/bin/false',XIAOSHU_AB_HTTP_URL:'http://127.0.0.1:1'}});
  let browser;
  try {
    const [port] = await once(app.stdout,'data',{signal:AbortSignal.timeout(20000)});
    assert.match(port.toString().trim(),/^\d+$/);
    const base='http://127.0.0.1:'+port.toString().trim();
    browser=await chromium.launch({channel:'chrome',chromiumSandbox:true});
    async function terminal(room,width,height=820) {
      const page=await browser.newPage({viewport:{width,height},hasTouch:true,serviceWorkers:'block'});
      page.setDefaultTimeout(6000);
      await page.route('**/*', route=>{
        const url=new URL(route.request().url());
        const allowed=/^\/(?:$|static\/|api\/household\/(broadcast|members)|api\/parent\/device-directory|api\/parent\/freehand\/(sessions|focus)|api\/parent\/advanced\/(setup_passcode|unlock|status))/;
        return url.origin===base && allowed.test(url.pathname) ? route.continue() : route.fulfill({status:404,body:'{}'});
      });
      await page.addInitScript(()=>localStorage.setItem('xiaoshu_member_id','dad'));
      await page.goto(base+'/?kind='+(width===390?'phone':'desktop')+'&room='+room);
      await page.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
      return page;
    }
    const parent=await terminal('study',1280), pad=await terminal('kitchen',390);
    parent.on('dialog',dialog=>dialog.accept());
    let power = 'unknown';
    await parent.route('**/api/home/onkyo', route => route.fulfill({json:{model:'demo', reachable:true,
      tcp_responding:power !== 'unknown', zones:[{wired:true, room_name:'客厅',power}]}}));
    for (const [value, label] of [['unknown','电源未确认'],['standby','待机'],['on','开机']]) {
      power = value;
      await parent.evaluate(()=>document.querySelector('#parentToggle').click());
      await parent.waitForFunction(expected=>document.querySelector('#onkyoLine').textContent.includes(expected), label);
      await parent.evaluate(()=>document.querySelector('#parentToggle').click());
    }
    console.log('Onkyo: unknown, standby and on rendered separately');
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
    for (const device of [parent, pad]) {
      await device.evaluate(()=>document.querySelector('#deviceRefresh').click());
      await device.waitForFunction(()=>document.querySelector('#deviceList').textContent.includes('安桥功放'));
      const listing = device.locator('#deviceList');
      assert.match(await listing.textContent(), /台灯.*开启/);
      assert.doesNotMatch(await listing.textContent(), /light\.study|Bearer/);
      assert.match(await device.locator('#deviceNote').textContent(), /HA 实体只读：已配置/);
      assert.match(await listing.textContent(), /厨房/);
      assert.match(await listing.textContent(), /书房/);
      assert.match(await device.locator('#deviceNote').textContent(), /影音登记快照：2023-/);
      assert.match(await listing.textContent(), /影音登记（非实时）/);
      assert.match(await listing.textContent(), /家庭计算节点.*demo-local.*隧道与代理可达/);
      for (const [alias, label] of [['10.1.2.3','Windows 工作站'],['192.168.2.3','Windows 工作站'],
          ['demo-ha','家庭自动化主机'],['苹果电视','房间待确认 · Apple TV 3'],
          ['DLNA','客厅 · 华为机顶盒'],['Google Cast','安桥功放'],['Onkyo','安桥功放']]) {
        await device.evaluate(alias=>{
          const filter=document.querySelector('#deviceSearch');
          filter.value=alias; filter.dispatchEvent(new Event('input'));
        },alias);
        const results = listing.locator('strong');
        assert.equal(await results.count(),1);
        assert.ok((await results.textContent()).includes(label));
        if (alias==='苹果电视'||alias==='DLNA') assert.match(await listing.textContent(),/未读取在线或播放状态/);
      }
      assert.match(await listing.textContent(), /安桥功放/);
      assert.doesNotMatch(await listing.textContent(), /厨房|书房|MQTT/);
    }
    console.log('Desktop and phone: authenticated rooms, media snapshot and Cast alias passed');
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
    // Synthetic journal B stays behind A in the list, even after B changes.
    const sid='20261227-100000-abcdef';
    function create(id, stamp) {
      const folder=join(tmp,'sessions',id), journal=join(folder,'log','journal.jsonl');
      mkdirSync(join(folder,'log'),{recursive:true});
      writeFileSync(join(folder,'session.json'),JSON.stringify({id,cwd:'/demo',title:id,interactive:true}));
      writeFileSync(journal,JSON.stringify({kind:'user',text:'合成任务'})+'\n');
      utimesSync(journal,stamp,stamp);
      return journal;
    }
    create('20261227-120000-bbbbbb',1700000900);
    const journal=create(sid,1700000000);
    await parent.evaluate(()=>document.querySelector('#fhOpen').click());
    await parent.locator('#fhSession').selectOption(sid);
    await parent.locator('#fhFocus').click();
    await parent.waitForFunction(()=>document.querySelector('#fhFocus').getAttribute('aria-pressed')==='true');
    await parent.locator('#fhClose').click();
    utimesSync(journal,1700000200,1700000200);
    await pad.evaluate(()=>{
      const input=document.querySelector('#textInput');
      input.value='刚才那个任务现在怎么样了？'; input.form.requestSubmit();
    });
    await pad.waitForFunction(()=>document.body.textContent.includes('自关注后有新记录'));
    const focusCard = pad.locator('#visualCard[data-kind="task_focus"]');
    assert.match(await focusCard.textContent(), /我关注的任务.*最近记录.*尚未确认/s);
    await focusCard.getByRole('button', {name:'再查一次'}).tap();
    await pad.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('上次查询后未见新记录'));
    utimesSync(journal,1700000300,1700000300);
    await pad.evaluate(()=>{
      const input=document.querySelector('#textInput');
      input.value='那现在呢？'; input.form.requestSubmit();
    });
    await pad.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('上次查询后有新记录'));
    assert.equal(await pad.locator('.focus-refresh').count(),1);
    const askComputer = text => pad.evaluate(value=>{
      const input=document.querySelector('#textInput');
      input.value=value; input.form.requestSubmit();
    },text);
    await askComputer('小舒，家里的电脑现在都在忙什么？');
    const machines = pad.locator('#visualCard[data-kind="compute_status"]');
    await machines.waitFor();
    assert.match(await machines.textContent(), /关注后有新记录/);
    assert.doesNotMatch(await machines.textContent(), /demo-win|demo-local|合成任务/);
    await machines.getByRole('button', {name:'再查一次'}).tap();
    await machines.waitFor();
    await askComputer('那我关注的任务呢？');
    await focusCard.waitFor();
    console.log('Compute overview, scoped refresh and return to focused task passed');
    await pad.evaluate(()=>document.querySelector('#fhOpen').click());
    await pad.waitForFunction(()=>document.querySelector('#fhFocus').getAttribute('aria-pressed')==='true');
    assert.equal(await pad.locator('#fhSession').inputValue(),sid);
    await pad.locator('#fhFocus').click();
    await pad.waitForFunction(()=>document.querySelector('#fhFocus').getAttribute('aria-pressed')==='false');
    await pad.locator('#fhClose').click();
    await parent.evaluate(()=>document.querySelector('#fhOpen').click());
    await parent.locator('#fhSession').selectOption('20261227-120000-bbbbbb');
    await parent.locator('#fhFocus').click();
    await parent.waitForFunction(()=>document.querySelector('#fhFocus').getAttribute('aria-pressed')==='true');
    await parent.locator('#fhClose').click();
    await askComputer('我关注的任务有结果了吗？');
    await pad.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('实验目标未通过'));
    const result = await focusCard.textContent();
    assert.match(result, /演示.*执行结束.*实验目标未通过.*执行方报告已完成/s);
    assert.doesNotMatch(result, /run-demo|contract-demo|已验收/);
    await askComputer('验收了吗？');
    await pad.waitForFunction(()=>document.querySelector('#botBubble').textContent.includes('没有本人验收记录'));
    console.log('Synthetic outcome: executed, target failed, no owner acceptance passed');
    console.log('Desktop focus, phone live follow-up, correct history and clear passed');
    await pad.evaluate(()=>{
      const input=document.querySelector('#textInput');
      input.value='阅读灯开着吗？'; input.form.requestSubmit();
    });
    await pad.waitForFunction(()=>document.body.textContent.includes('书房台灯：开启'));
    console.log('Real loopback REST: scoped entity, directory and phone alias passed');
    await pad.evaluate(()=>{const mode=document.querySelector('#broadcastMode');mode.value='muted';mode.dispatchEvent(new Event('change'));});
    await pad.reload();
    await pad.waitForFunction(()=>document.querySelector('#connText').textContent.includes('·'));
    await send('','测试二');
    await parent.waitForFunction(()=>document.querySelector('#broadcastResult').textContent.includes('已跳过 1'));
    assert.equal(await parent.locator('#broadcastText').textContent(),'测试二');
    assert.equal(await pad.locator('#broadcastText').textContent(),'');
    await parent.evaluate(()=>document.querySelector('#advancedLockNowBtn').click());
    assert.equal(await parent.locator('#deviceList').textContent(),'');
    assert.equal(await parent.locator('#deviceSearch').inputValue(),'');
    console.log('Two Chrome clients: admin send, room isolation, displayed receipt, DND after reconnect and skip count passed');
    function windowsFixture(age) {
      if(w3){
        const fs=require('node:fs');
        const stamp=Number(fs.readFileSync('/proc/uptime','ascii').split(' ')[0]);
        const record={schema:'ab.windows.binding.v1',state:age===null?'revoked':'fresh'};
        if(age!==null)Object.assign(record,{
          host:'demo-win',binding:'1'.repeat(32),pin:'SHA256:'+'x'.repeat(43),
          received_ns:Math.floor((stamp-age)*1e9),boot_id:fs.readFileSync('/proc/sys/kernel/random/boot_id','ascii').trim(),
          resources_v1:{cpu_pct:13,disk_mib:[512,102400],gpus:[[0,42,6144,8192]]}
        });
        writeFileSync(join(view,'windows-node.json'),JSON.stringify(record),{mode:0o600});
        return;
      }
      writeFileSync(join(tmp,'windows-snapshot.json'),JSON.stringify({
        host:'DEMO-WIN',node:'win-label',sampled_at:Math.floor(Date.now()/1000)-age,
        state:'verified',ab_process:false,
        resources_v1:{cpu_pct:13,memory_mib:[1024,8192],disk_mib:[512,102400],uptime_s:3600,gpus:[[0,42,6144,8192]]}
      }),{mode:0o600});
    }
    // Exercise the actual touch targets, not a click injected into an invisible DOM node.
    for (const [width,height] of [[320,568],[375,580],[390,844],[430,932],[1280,820]]) {
      const screen=await terminal('study',width,height);
      const tap = selector => screen.locator(selector).tap();
      for (const id of ['parentToggle','advancedTabBtn','advancedConfigToggleBtn']) await tap('#'+id);
      await screen.locator('#advancedPasscodeInput').fill('128456');
      await tap('#advancedPasscodeForm button[type=submit]');
      await screen.locator('#advancedConfigPanel').waitFor();
      const nav = screen.locator('#advancedCategories button');
      assert.equal(await nav.count(),7);
      const read = screen.locator('#deviceRefresh');
      assert.ok(await read.evaluate(el=>{
        const r=el.getBoundingClientRect();
        return document.elementFromPoint(r.x+r.width/2,r.y+r.height/2)===el;
      }), `directory should be on screen at ${width}`);
      await read.tap();
      await screen.locator('#deviceList').getByText(/安桥功放/).first().waitFor();
      windowsFixture(0);
      await tap('#nodeRefresh');
      await screen.waitForFunction(()=>document.querySelector('#deviceNote').textContent.includes('仅节点'));
      const nodes = screen.locator('#deviceList');
      assert.equal(await nodes.locator('strong').count(),5);
      assert.match(await nodes.textContent(), w3?/Windows 工作站.*节点已响应.*iPhone 6s.*待配对/:/Windows 工作站.*身份已核实.*iPhone 6s.*待配对/);
      assert.doesNotMatch(await nodes.textContent(), /安桥|台灯|厨房/);
      await screen.locator('#deviceSearch').fill('192.168.2.18');
      assert.equal(await nodes.locator('strong').count(),1);
      assert.match(await nodes.textContent(), /Windows 工作站.*独立管理口.*192\.168\.2\.18/);
      assert.match(await nodes.textContent(), /CPU 13%.*系统盘可用.*GPU 0 42%.*显存可用 6\.0\/8\.0 GiB/);
      assert.ok(await nodes.evaluate(el=>el.scrollWidth<=el.clientWidth+1),`Windows overflow: ${width}`);
      windowsFixture(65);
      await tap('#nodeRefresh');
      await nodes.getByText(w3?/节点响应已过期/:/系统快照已过期/).first().waitFor();
      assert.match(await nodes.textContent(), /Windows 工作站.*系统状态未知/);
      assert.doesNotMatch(await nodes.textContent(), /GPU 0|CPU 13%|AB 进程|身份已核实/);
      if(w3){
        windowsFixture(null);
        await tap('#nodeRefresh');
        await nodes.getByText(/节点配对已撤销/).first().waitFor();
        assert.doesNotMatch(await nodes.textContent(), /GPU 0|CPU 13%|节点已响应|SHA256:/);
      }
      await screen.locator('#deviceSearch').fill('demo-local');
      assert.equal(await nodes.locator('strong').count(),1);
      for (const [i,target] of ['deviceHeading','fhOpen','relayPanel','voiceprintSection',
          'roleWorkflowSection','advMemberBar','changePasscodeForm'].entries()) {
        await nav.nth(i).tap();
        assert.equal(await nav.nth(i).getAttribute('aria-pressed'),'true');
        assert.ok(await screen.locator('#'+target).isVisible(),target);
        assert.ok(await screen.locator('#parentDrawer').evaluate(el=>el.scrollWidth<=el.clientWidth+1),
          `horizontal overflow: ${width}, ${target}`);
      }
      await tap('.drawer-tab[data-tab=daily]');
      await tap('#openVoiceprintBtn');
      await screen.locator('#voiceprintSection').waitFor();
      await tap('#advancedLockNowBtn');
      await screen.locator('#advancedConfigPanel').waitFor({state:'hidden'});
      assert.equal(await screen.locator('#deviceList').textContent(),'');
      await screen.close();
      console.log(`${width}px: unlock, seven categories, directory, voiceprint shortcut and lock passed`);
    }
  } finally {
    if(browser) await browser.close();
    if(app.exitCode===null) {app.kill(); await once(app,'exit',{signal:AbortSignal.timeout(5000)});}
    rmSync(tmp,{recursive:true,force:true});
    if(privateRoot)rmSync(privateRoot,{recursive:true,force:true});
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
