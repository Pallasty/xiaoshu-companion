// Exercise Wrangler's actual JS + Text modules without sockets or account credentials.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {exportJWK, generateKeyPair, SignJWT} from 'jose';

const output = process.argv[2];
if (!output || process.argv.length !== 3) throw new Error('Usage: node verify-built.mjs DRY_RUN_OUTDIR');
const config = JSON.parse(readFileSync(new URL('wrangler.jsonc', import.meta.url)));
const files = readdirSync(output);
const html = files.find(name => /^[a-f0-9]+-trial\.html$/.test(name));
assert.ok(html);
assert.deepEqual(files.filter(name => !['README.md','index.js','index.js.map'].includes(name)), [html]);
const bytes = readFileSync(join(output,html));
assert.deepEqual(bytes, execFileSync('python3', ['-IB','../../scripts/build_iphone_trial.py'], {cwd:import.meta.dirname}));

const now = Math.floor(Date.now()/1000);
const keys = await generateKeyPair('RS256');
const env = {
  TRIAL_HOST:'trial.example.org', ACCESS_TEAM:'synthetic', ACCESS_AUD:'b'.repeat(64),
  HOME_IPV4:'192.0.2.7', ACCESS_SUB:'sample', ENABLED:'yes', START:String(now-60), END:String(now+300),
  ACCESS_JWKS:JSON.stringify({keys:[{...await exportJWK(keys.publicKey), kid:'demo', alg:'RS256'}]}),
};
const token = await new SignJWT({type:'app', iss:'https://synthetic.cloudflareaccess.com',
  aud:[env.ACCESS_AUD], sub:env.ACCESS_SUB, iat:now, exp:now+600})
  .setProtectedHeader({alg:'RS256', kid:'demo'}).sign(keys.privateKey);
const tmp = mkdtempSync(join(tmpdir(),'trial-test-'));
try {
  writeFileSync(join(tmp,html),bytes);
  writeFileSync(join(tmp,'index.js'),readFileSync(join(output,'index.js')));
  writeFileSync(join(tmp,'run.js'), `
    import worker from './index.js';
    import page from './${html}';
    export default { async test() {
      const active = ${JSON.stringify(env)};
      const url = 'https://trial.example.org/';
      const headers = {'Cf-Access-Jwt-Assertion': '${token}', 'CF-Connecting-IP': active.HOME_IPV4};
      async function expect(status, policy, auth = headers) {
        const r = await worker.fetch(new Request(url, {headers:auth, cf:{colo:'TEST'}}),policy);
        if (r.status !== status || await r.text() !== (status === 200 ? page : '')) {
          throw new Error('Unexpected trial response: '+r.status+' instead of '+status);
        }
      }
      await expect(403, ${JSON.stringify(config.vars)});
      await expect(403, active, {'CF-Connecting-IP':active.HOME_IPV4});
      await expect(403, {...active, ACCESS_SUB:'another-parent'});
      await expect(403, {...active, HOME_IPV4:undefined});
      await expect(200, active);
      // Same signed session after leaving home, even with a claimed forwarded address.
      await expect(403, active, {...headers, 'CF-Connecting-IP':'192.0.2.18', 'X-Forwarded-For':active.HOME_IPV4});
      await expect(403, active, {'Cf-Access-Jwt-Assertion':'${token}'});
      await expect(403, active, {...headers, 'CF-Worker':'example.org'});
      await expect(403, {...active, ENABLED:'no'});
      await expect(403, {...active, END:'${now}'});
    }};`);
  writeFileSync(join(tmp,'test.capnp'), `using Workerd = import "/workerd/workerd.capnp";
    const config :Workerd.Config = (services = [(name = "trial", worker = (
      compatibilityDate = "${config.compatibility_date}", modules = [
        (name = "run.js", esModule = embed "run.js"),
        (name = "index.js", esModule = embed "index.js"),
        (name = "${html}", text = embed "${html}")
      ]))]);`);
  execFileSync('workerd', ['test','test.capnp'], {cwd:tmp, stdio:'inherit',timeout:15000});
} finally {
  rmSync(tmp, {recursive:true,force:true});
}
