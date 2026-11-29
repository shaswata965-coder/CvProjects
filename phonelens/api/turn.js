/**
 * Relay (TURN) credentials for PhoneLens's live share: a Vercel serverless function.
 *
 * Two devices on different networks often can't connect directly (mobile data,
 * strict firewalls); then a TURN relay forwards their encrypted stream. Without
 * configuration the app uses a free public relay. For a dependable one, create a
 * TURN key in Cloudflare (Realtime → TURN) and set, in the Vercel project:
 *
 *   CLOUDFLARE_TURN_KEY_ID          the key's id
 *   CLOUDFLARE_TURN_KEY_API_TOKEN   its API token (kept here on the server, never sent to browsers)
 *
 * The app asks GET api/turn when sharing or watching starts and gets short-lived
 * credentials back. Unconfigured, this answers 204 and the app falls back.
 */
const TTL_S = 24 * 3600;

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  // only PhoneLens pages (same site) should mint relay credentials
  const site = req.headers['sec-fetch-site'];
  if (site && site !== 'same-origin') return res.status(403).json({ error: 'forbidden' });
  const id = process.env.CLOUDFLARE_TURN_KEY_ID;
  const token = process.env.CLOUDFLARE_TURN_KEY_API_TOKEN;
  if (!id || !token) return res.status(204).end();
  try {
    const r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(id)}/credentials/generate-ice-servers`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ ttl: TTL_S }),
    });
    if (!r.ok) return res.status(502).json({ error: `Cloudflare answered ${r.status}` });
    const body = await r.json();
    const list = Array.isArray(body.iceServers) ? body.iceServers : [body.iceServers];
    // browsers block port 53; drop those URLs
    const iceServers = list
      .filter(Boolean)
      .map((s) => ({ ...s, urls: [].concat(s.urls).filter((u) => !/:53(\?|$)/.test(u)) }))
      .filter((s) => s.urls.length);
    return res.status(200).json({ iceServers });
  } catch (e) {
    return res.status(502).json({ error: String(e?.message ?? e) });
  }
}
