/**
 * Relay (TURN) credentials for PhoneLens's live share: a Vercel serverless function.
 *
 * Two devices on different networks often can't connect directly (mobile data,
 * strict firewalls); only a TURN relay, which forwards their encrypted stream,
 * connects them. There is no dependable free relay without an account, so set
 * ONE of these in the Vercel project (Settings → Environment Variables), then redeploy:
 *
 *   Cloudflare (1,000 GB a month free, then $0.05/GB): Realtime → TURN Server → create a TURN key
 *     CLOUDFLARE_TURN_KEY_ID, CLOUDFLARE_TURN_KEY_API_TOKEN
 *     (a TURN key, not a "Serverless SFU" app: an SFU App ID / App Secret is rejected here)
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
/** Values as set in the dashboard, without the spaces or line breaks that pasting adds. */
const env = new Proxy(process.env, { get: (e, k) => (typeof e[k] === 'string' ? e[k].trim() : e[k]) });

/** A configured relay that doesn't work: the app shows `message` so the setup can be fixed. */
class RelayError extends Error {
  constructor(provider, message) {
    super(message);
    this.provider = provider;
  }
}

async function cloudflare() {
  const id = env.CLOUDFLARE_TURN_KEY_ID;
  const token = env.CLOUDFLARE_TURN_KEY_API_TOKEN;
  if (!id || !token) return null;
  const r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(id)}/credentials/generate-ice-servers`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ ttl: TTL_S }),
  });
  if (r.status === 404) {
    // describe the value (never show it) so a mix-up is visible: token in the ID variable, extra characters…
    const shape = /^[0-9a-f]{32}$/i.test(id)
      ? 'is 32 hex digits, shaped like a key ID, but Cloudflare has no TURN key with it: an SFU App ID, a deleted key, or a stale deployment'
      : `is ${id.length} characters, not the 32 hex digits of a key ID${id.length > 32 ? ' (is the API token in the ID variable?)' : ''}`;
    throw new RelayError(
      'Cloudflare',
      `Cloudflare does not know this TURN key (404). The CLOUDFLARE_TURN_KEY_ID value ${shape}. Use the Turn Token ID from Realtime → TURN Server, not a Serverless SFU App ID, and redeploy after changing it.`,
    );
  }
  if (r.status === 401 || r.status === 403)
    throw new RelayError('Cloudflare', `Cloudflare rejected the token (${r.status}). CLOUDFLARE_TURN_KEY_API_TOKEN must be the API token shown when the TURN key was created, not an SFU App Secret.`);
  if (!r.ok) throw new RelayError('Cloudflare', `Cloudflare answered ${r.status}.`);
  const body = await r.json();
  return { provider: 'Cloudflare', iceServers: Array.isArray(body.iceServers) ? body.iceServers : [body.iceServers] };
}

async function metered() {
  const app = env.METERED_TURN_APP;
  const key = env.METERED_TURN_API_KEY;
  if (!app || !key) return null;
  const r = await fetch(`https://${encodeURIComponent(app)}.metered.live/api/v1/turn/credentials?apiKey=${encodeURIComponent(key)}`);
  if (!r.ok) throw new RelayError('Metered', `Metered answered ${r.status}: check METERED_TURN_APP and METERED_TURN_API_KEY.`);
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
    return res.status(502).json({ provider: e?.provider ?? null, error: String(e?.message ?? e) });
  }
}
