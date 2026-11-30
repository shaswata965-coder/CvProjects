/**
 * How a phone and a screen on different networks reach each other.
 *
 * WebRTC first tries a direct connection: on the same network, or across the
 * internet after STUN tells each device its public address. That fails behind
 * symmetric or carrier-grade NAT (common on mobile data) and strict firewalls;
 * then only a TURN relay can connect them, forwarding the (still end-to-end
 * encrypted) traffic. One device with a working relay is enough.
 *
 * There is no dependable free relay without an account: PeerJS's own
 * (*.turn.peerjs.com) no longer exist, and Metered's public "Open Relay" no
 * longer answers. So the relay comes from this site's configuration:
 *  1. VITE_ICE_SERVERS: a fixed list given at build time (replaces everything here).
 *  2. Short-lived credentials from an endpoint: this site's own api/turn (a Vercel
 *     function: Cloudflare, Metered or any TURN server, set by environment variables),
 *     or VITE_TURN_CREDENTIALS_URL (e.g. Metered's REST API, for static hosting).
 *  3. Your own TURN server with a shared secret (coturn "use-auth-secret"):
 *     VITE_TURN_URLS + VITE_TURN_SECRET.
 * Without any of these, only direct connections are possible.
 */
const env = import.meta.env;

const STUN: RTCIceServer[] = [{ urls: ['stun:stun.l.google.com:19302', 'stun:stun.cloudflare.com:3478'] }];
const TTL_S = 24 * 3600;

export interface IceSetup {
  config: RTCConfiguration;
  /** Who provides the relay ("Cloudflare", "Metered", "TURN server"), or null when none is set up. */
  relay: string | null;
  /** A relay is set up but its credentials could not be obtained: why (e.g. a wrong key). */
  relayError: string | null;
}

type Fetched = { servers: RTCIceServer[]; provider: string } | { provider: string | null; error: string } | null;

/** TURN REST credentials: username "expiry:name", password base64(HMAC-SHA1(secret, username)). */
async function sharedSecretCredentials(urls: string[], secret: string): Promise<RTCIceServer> {
  const username = `${Math.floor(Date.now() / 1000) + TTL_S}:phonelens`;
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey('raw', enc.encode(secret), { name: 'HMAC', hash: 'SHA-1' }, false, ['sign']);
  const sig = new Uint8Array(await crypto.subtle.sign('HMAC', key, enc.encode(username)));
  return { urls, username, credential: btoa(String.fromCharCode(...sig)) };
}

const isServer = (s: unknown): s is RTCIceServer =>
  !!s && typeof s === 'object' && (typeof (s as RTCIceServer).urls === 'string' || Array.isArray((s as RTCIceServer).urls));
const urlsOf = (s: RTCIceServer) => (Array.isArray(s.urls) ? s.urls : [s.urls]);
const hasTurn = (servers: RTCIceServer[]) => servers.some((s) => urlsOf(s).some((u) => /^turns?:/i.test(u)));

/** Short-lived relay credentials from an endpoint, or null when there is none (404, 204, offline…). */
async function fetchCredentials(): Promise<Fetched> {
  const own = !env.VITE_TURN_CREDENTIALS_URL;
  const url = env.VITE_TURN_CREDENTIALS_URL || new URL(`${env.BASE_URL}api/turn`, location.href).href;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 5000);
  try {
    const r = await fetch(url, { cache: 'no-store', signal: ctl.signal });
    if (r.status === 204 || r.status === 404 || !/json/.test(r.headers.get('content-type') ?? '')) return null; // none set up
    const j: unknown = await r.json();
    if (!r.ok) {
      // set up, but not working: api/turn.js says why ({ provider, error })
      const { provider, error } = (j ?? {}) as { provider?: unknown; error?: unknown };
      return { provider: typeof provider === 'string' ? provider.slice(0, 24) : null, error: typeof error === 'string' ? error.slice(0, 300) : `The relay setup answered ${r.status}.` };
    }
    // Metered answers with an array, api/turn.js with { iceServers, provider }
    const list = Array.isArray(j) ? j : (j as { iceServers?: unknown })?.iceServers;
    const servers = Array.isArray(list) ? list.filter(isServer) : [];
    if (!hasTurn(servers)) return null;
    const named = (j as { provider?: unknown })?.provider;
    return { servers, provider: typeof named === 'string' ? named.slice(0, 24) : own ? 'this site' : new URL(url).hostname };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** `?relay=1` forces every connection through the relay: a way to test the cross-network path from one network. */
export const forceRelay = () => new URLSearchParams(location.search).get('relay') === '1';

export async function iceSetup(): Promise<IceSetup> {
  const iceTransportPolicy: RTCIceTransportPolicy = forceRelay() ? 'relay' : 'all';
  if (env.VITE_ICE_SERVERS) {
    const iceServers = JSON.parse(env.VITE_ICE_SERVERS) as RTCIceServer[];
    return { config: { iceServers, iceTransportPolicy }, relay: hasTurn(iceServers) ? 'TURN server' : null, relayError: null };
  }
  const fetched = await fetchCredentials();
  if (fetched && 'servers' in fetched)
    return { config: { iceServers: [...STUN, ...fetched.servers], iceTransportPolicy }, relay: fetched.provider, relayError: null };
  if (env.VITE_TURN_URLS && env.VITE_TURN_SECRET) {
    const urls = env.VITE_TURN_URLS.split(',').map((u) => u.trim()).filter(Boolean);
    const relay = await sharedSecretCredentials(urls, env.VITE_TURN_SECRET);
    return { config: { iceServers: [...STUN, relay], iceTransportPolicy }, relay: 'TURN server', relayError: null };
  }
  if (fetched) return { config: { iceServers: STUN, iceTransportPolicy }, relay: fetched.provider ?? 'relay', relayError: fetched.error };
  return { config: { iceServers: STUN, iceTransportPolicy }, relay: null, relayError: null };
}

/**
 * Can this device get an address on the relay? Gathers relay-only candidates
 * for a few seconds: answers whether connections from other networks have a
 * fallback when a direct path is blocked.
 */
export async function relayWorks(config: RTCConfiguration, ms = 7000): Promise<boolean> {
  if (!hasTurn(config.iceServers ?? [])) return false;
  const pc = new RTCPeerConnection({ ...config, iceTransportPolicy: 'relay' });
  try {
    const found = new Promise<boolean>((resolve) => {
      pc.onicecandidate = (e) => (e.candidate ? / typ relay /.test(e.candidate.candidate) && resolve(true) : resolve(false));
      setTimeout(() => resolve(false), ms);
    });
    pc.createDataChannel('relay-check');
    await pc.setLocalDescription(await pc.createOffer());
    return await found;
  } catch {
    return false;
  } finally {
    pc.close();
  }
}

export type Route = 'direct' | 'relayed';

/** Whether a live connection goes straight between the devices or through the relay. */
export async function routeOf(pc: RTCPeerConnection | undefined | null): Promise<Route | null> {
  if (!pc || pc.connectionState !== 'connected') return null;
  try {
    const stats = await pc.getStats();
    let pair: RTCIceCandidatePairStats | undefined;
    stats.forEach((r) => {
      if (r.type === 'transport' && r.selectedCandidatePairId) pair = stats.get(r.selectedCandidatePairId);
    });
    // Firefox has no transport.selectedCandidatePairId
    if (!pair) stats.forEach((r) => r.type === 'candidate-pair' && (r.selected || (r.nominated && r.state === 'succeeded')) && (pair ??= r));
    if (!pair) return null;
    const types = [stats.get(pair.localCandidateId)?.candidateType, stats.get(pair.remoteCandidateId)?.candidateType];
    return types.includes('relay') ? 'relayed' : 'direct';
  } catch {
    return null;
  }
}
