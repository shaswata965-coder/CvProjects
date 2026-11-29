/**
 * Relay (TURN) credentials for PhoneLens's live share: a Vercel serverless function.
 *
 * Two devices on different networks often can't connect directly (mobile data,
 * strict firewalls); only a TURN relay, which forwards their encrypted stream,
 * connects them. There is no dependable free relay without an account, so set
 * ONE of these in the Vercel project (Settings → Environment Variables), then redeploy:
 *
 *   Cloudflare (1,000 GB a month free, then $0.05/GB): Realtime → TURN → create a key
 *     CLOUDFLARE_TURN_KEY_ID, CLOUDFLARE_TURN_KEY_API_TOKEN
 *   Metered (free account, 20 GB a month): dashboard → TURN credentials
 *     METERED_TURN_APP (the "<app>" in <app>.metered.live), METERED_TURN_API_KEY
 *   Any TURN server with fixed credentials (your coturn, ExpressTURN, …):
 *     TURN_URLS (comma-separated turn:/turns: URLs), TURN_USERNAME, TURN_CREDENTIAL
 *
 * The app asks GET api/turn when sharing or watching starts and gets
 * { iceServers, provider }. Keys stay here on the server. Unconfigured, this
 * answers 204 and the app connects directly only.
 */
const TTL_S = 24 * 3600;
const env = process.env;

async function cloudflare() {
  const id = env.CLOUDFLARE_TURN_KEY_ID;
  const token = env.CLOUDFLARE_TURN_KEY_API_TOKEN;
  if (!id || !token) return null;
  const r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(id)}/credentials/generate-ice-servers`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ ttl: TTL_S }),
  });
  if (!r.ok) throw new Error(`Cloudflare answered ${r.status}`);
  const body = await r.json();
  return { provider: 'Cloudflare', iceServers: Array.isArray(body.iceServers) ? body.iceServers : [body.iceServers] };
}

async function metered() {
  const app = env.METERED_TURN_APP;
  const key = env.METERED_TURN_API_KEY;
  if (!app || !key) return null;
  const r = await fetch(`https://${encodeURIComponent(app)}.metered.live/api/v1/turn/credentials?apiKey=${encodeURIComponent(key)}`);
  if (!r.ok) throw new Error(`Metered answered ${r.status}`);
  return { provider: 'Metered', iceServers: await r.json() };
}

function fixed() {
  if (!env.TURN_URLS) return null;
  const urls = env.TURN_URLS.split(',').map((u) => u.trim()).filter(Boolean);
  return { provider: 'TURN server', iceServers: [{ urls, username: env.TURN_USERNAME, credential: env.TURN_CREDENTIAL }] };
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  // only PhoneLens pages (same site) should get relay credentials
  const site = req.headers['sec-fetch-site'];
  if (site && site !== 'same-origin') return res.status(403).json({ error: 'forbidden' });
  try {
    const found = (await cloudflare()) ?? (await metered()) ?? fixed();
    if (!found) return res.status(204).end();
    // browsers block port 53; drop those URLs
    const iceServers = found.iceServers
      .filter(Boolean)
      .map((s) => ({ ...s, urls: [].concat(s.urls).filter((u) => typeof u === 'string' && !/:53(\?|$)/.test(u)) }))
      .filter((s) => s.urls.length);
    return res.status(200).json({ provider: found.provider, iceServers });
  } catch (e) {
    return res.status(502).json({ error: String(e?.message ?? e) });
  }
}
