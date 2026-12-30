import assert from 'node:assert/strict';
import { test } from 'node:test';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { exportJWK, generateKeyPair, SignJWT } from 'jose';
import { serve } from './gate.mjs';

const html = execFileSync('python3', ['-IB', '../../scripts/build_iphone_trial.py'],
  {cwd:import.meta.dirname, encoding:'utf8'});
const now = Math.floor(Date.now()/1000);
const url = 'https://trial.example.org/';
const {privateKey, publicKey} = await generateKeyPair('RS256');
const key = {...await exportJWK(publicKey), kid:'test-key', alg:'RS256'};
const env = {
  TRIAL_HOST:'trial.example.org', ACCESS_TEAM:'synthetic', ACCESS_AUD:'a'.repeat(64),
  HOME_IPV4:'192.0.2.7', ACCESS_SUB:'test-parent', ACCESS_JWKS:JSON.stringify({keys:[key]}),
  START:String(now-30), END:String(now+600), ENABLED:'yes',
};
const sign = (changes={}, signingKey=privateKey) => new SignJWT({
  type:'app', iss:'https://synthetic.cloudflareaccess.com', aud:[env.ACCESS_AUD],
  sub:env.ACCESS_SUB, iat:now-10, exp:now+3600, ...changes,
}).setProtectedHeader({alg:'RS256',kid:key.kid}).sign(signingKey);
const valid = await sign();
function check({address=url, method='GET', token=valid, headers={}, settings={}, page=html,
                client=env.HOME_IPV4, edge=true}={}) {
  const request = new Request(address, {method, headers:{
    ...(client ? {'CF-Connecting-IP':client} : {}),
    ...(token ? {'Cf-Access-Jwt-Assertion':token} : {}), ...headers,
  }});
  if (edge) Object.defineProperty(request, 'cf', {value:{colo:'TEST'}});
  return serve(request, {...env,...settings}, page);
}
async function denied(options) {
  const response = await check(options);
  assert.equal(response.status,403);
  assert.match(response.headers.get('cache-control'), /no-store/);
  assert.equal(await response.text(),'');
}

test('explicit grant returns only the reviewed B14 bytes without cookies or caching',async()=>{
  const result = await check();
  assert.equal(result.status,200);
  assert.match(result.headers.get('content-security-policy'), /frame-ancestors 'none'/);
  assert.match(result.headers.get('cache-control'), /no-store/);
  assert.equal(result.headers.get('set-cookie'),null);
  assert.equal(result.headers.get('content-type'),'text/html; charset=utf-8');
  assert.equal(await result.text(),html);
  assert.equal(createHash('sha256').update(html).digest('hex'),'46a4afd1cafddb31c10f4d330ee774991ec75421738852a9ab5e220334d0a1cb');
  await denied({page:html+'extra'});
});
test('a valid parent session cannot follow the phone off the approved network',async()=>{
  const client = '192.0.2.8';
  const headers = {'X-Forwarded-For':env.HOME_IPV4, 'X-Real-IP':env.HOME_IPV4,
    Forwarded:`for=${env.HOME_IPV4}`, 'True-Client-IP':env.HOME_IPV4};
  await denied({client, headers});
  await denied({client:null, headers});
  await denied({edge:false});
  await denied({headers:{'CF-Worker':'example.org'}});
  await denied({headers:{'CF-Connecting-IPv6':'2001:db8::1'}});
  await denied({client:`${env.HOME_IPV4}, ${client}`});
  await denied({client:'::ffff:192.0.2.7'});
  await denied({token:await sign({sub:'not-owner'})});
  assert.equal((await check()).status,200);
});
test('no implicit network, ranges, ambiguous addresses or shared local NAT space',async()=>{
  for (const client of [null,'*','0.0.0.0/0','192.0.2.0/24','192.0.2.007','192.0.2.300',
      '192.0.2.7, 192.0.2.8','10.0.0.1','172.31.0.1','192.168.1.1','127.0.0.1',
      '169.254.1.1','0.0.0.0','100.64.0.1','100.127.255.255','224.1.1.1','255.255.255.255',
      '2001:db8::1']) {
    await denied({client,settings:{HOME_IPV4:client}});
  }
});
test('no wildcard, direct asset, preview, query, other method or plain HTTP',async()=>{
  for (const address of ['http://trial.example.org/', 'https://preview.example.org/',
    'https://trial.example.org:9443/', url+'trial.html',url+'?key=1',url+'?']) await denied({address});
  for (const method of ['HEAD','OPTIONS','POST']) await denied({method});
});
test('Cookie, declared identity and syntax alone do not grant access',async()=>{
  await denied({token:null,headers:{Cookie:`CF_Authorization=${valid}`,'Cf-Access-Authenticated-User-Email':'demo@example.org'}});
  await denied({token:'broken'});
  const other = await generateKeyPair('RS256');
  await denied({token:await sign({},other.privateKey)});
  for (const changes of [{sub:'other'},{iss:'https://another.cloudflareaccess.com'},
    {aud:'other'},{type:'org'},{exp:now-1},{exp:undefined},{iat:now+90},{nbf:now+120}]) {
    await denied({token:await sign(changes)});
  }
});
test('incomplete, future, oversized or withdrawn grant always refuses an otherwise valid JWT',async()=>{
  for (const name of Object.keys(env)) await denied({settings:{[name]:undefined}});
  for (const settings of [{ENABLED:'no'},{START:String(now+60)},{END:String(now)},
    {END:String(now+7200)},{END:'Infinity'},{ACCESS_JWKS:'{}'},{ACCESS_TEAM:'fake.host'}]) await denied({settings});
});
test('no direct static binding, account, route, default or preview URLs in candidate',()=>{
  const config = JSON.parse(readFileSync(new URL('wrangler.jsonc',import.meta.url)));
  assert.equal(config.workers_dev,false);
  assert.equal(config.preview_urls,false);
  assert.deepEqual(config.vars, {ENABLED:'no'});
  for (const name of ['assets','routes','route','account_id','env','triggers']) assert.ok(!(name in config));
});
