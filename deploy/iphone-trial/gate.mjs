import { createLocalJWKSet, jwtVerify } from 'jose';

const reviewed = '46a4afd1cafddb31c10f4d330ee774991ec75421738852a9ab5e220334d0a1cb';
const headers = {
  'Cache-Control': 'private, no-store, no-transform',
  'Content-Security-Policy': "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'X-Robots-Tag': 'noindex, nofollow, noarchive',
};
const deny = () => new Response(null, {status: 403, headers});

function open(env) {
  const now = Math.floor(Date.now() / 1000);
  const start = Number(env.START);
  const end = Number(env.END);
  return env.ENABLED === 'yes' && /^\d{10}$/.test(env.START) && /^\d{10}$/.test(env.END)
    && start <= now && now < end && end - start <= 3600;
}

// Defense in depth behind a dedicated Access policy, not proof of physical Wi-Fi.
// Only accept a direct edge request from one independently verified IPv4 egress.
function fromHome(request, expected) {
  const { headers, cf } = request;
  if (!cf?.colo || headers.has('CF-Worker') || headers.has('CF-Connecting-IPv6')
      || typeof expected !== 'string' || headers.get('CF-Connecting-IP') !== expected) return false;
  const parts = expected.split('.');
  if (parts.length !== 4 || !parts.every(part => /^(0|[1-9]\d{0,2})$/.test(part) && Number(part) <= 255)) {
    return false;
  }
  const [a, b] = parts.map(Number);
  return a > 0 && a < 224 && a !== 10 && a !== 127
    && !(a === 100 && b >= 64 && b <= 127) && !(a === 169 && b === 254)
    && !(a === 172 && b >= 16 && b <= 31) && !(a === 192 && b === 168);
}

async function authorized(request, env) {
  const token = request.headers.get('Cf-Access-Jwt-Assertion');
  if (!token || !env.ACCESS_SUB || !env.ACCESS_TEAM || !/^[a-z0-9-]{1,63}$/.test(env.ACCESS_TEAM)
      || !/^[a-f0-9]{64}$/.test(env.ACCESS_AUD)) return false;

  // A short trial pins the team's public key set. No discovery from token headers or network.
  const keys = createLocalJWKSet(JSON.parse(env.ACCESS_JWKS));
  const {payload} = await jwtVerify(token, keys, {
    algorithms: ['RS256'], issuer: `https://${env.ACCESS_TEAM}.cloudflareaccess.com`,
    audience: env.ACCESS_AUD, subject: env.ACCESS_SUB, requiredClaims: ['exp', 'iat'],
  });
  return payload.type === 'app' && payload.iat <= Math.floor(Date.now() / 1000)
    && payload.exp > Math.floor(Date.now() / 1000);
}

export async function serve(request, env, html) {
  try {
    if (!open(env) || request.method !== 'GET' || !/^[a-z0-9-]+(?:\.[a-z0-9-]+)+$/.test(env.TRIAL_HOST)
        || request.url !== `https://${env.TRIAL_HOST}/`
        || !fromHome(request, env.HOME_IPV4) || !await authorized(request, env)) return deny();
    const bytes = new TextEncoder().encode(html);
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
    if (hex !== reviewed || !open(env)) return deny();
    return new Response(bytes, {headers: {...headers, 'Content-Type': 'text/html; charset=utf-8'}});
  } catch {
    return deny();
  }
}
