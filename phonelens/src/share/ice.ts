/**
 * How a phone and a screen on different networks reach each other.
 *
 * WebRTC first tries a direct connection: on the same network, or across the
 * internet after STUN tells each device its public address. That fails behind
 * symmetric or carrier-grade NAT (common on mobile data) and strict firewalls;
 * then a TURN relay forwards the (still end-to-end encrypted) traffic.
 *
 * Relays, in order of preference:
 *  1. VITE_ICE_SERVERS: a fixed list given at build time (replaces everything here).
 *  2. Short-lived credentials from an endpoint: VITE_TURN_CREDENTIALS_URL (e.g. Metered's
 *     REST API), or this site's own /api/turn (api/turn.js on Vercel, backed by Cloudflare).
 *  3. A TURN server with a shared secret (coturn's "use-auth-secret"): VITE_TURN_URLS +
 *     VITE_TURN_SECRET, by default Metered's free public Open Relay (20 GB a month, shared,
 *     no account), whose static-auth secret is published for public use.
 *
 * Note: PeerJS's own default relays (*.turn.peerjs.com) no longer exist.
 */
const env = import.meta.env;

const STUN: RTCIceServer[] = [{ urls: ['stun:stun.l.google.com:19302', 'stun:stun.cloudflare.com:3478'] }];

/** Metered Open Relay, static auth: UDP on 80, TCP and TLS on 443 (gets through most firewalls). */
const OPEN_RELAY_URLS = [
  'turn:staticauth.openrelay.metered.ca:80',
  'turn:staticauth.openrelay.metered.ca:443?transport=tcp',
  'turns:staticauth.openrelay.metered.ca:443?transport=tcp',
];
const OPEN_RELAY_SECRET = 'openrelayprojectsecret';
const TTL_S = 24 * 3600;

export type RelayKind =
  /** VITE_ICE_SERVERS or VITE_TURN_URLS */
  | 'custom'
  /** credentials from /api/turn or VITE_TURN_CREDENTIALS_URL */
  | 'account'
  /** Metered's free public relay */
  | 'open-relay';

export interface IceSetup {
  config: RTCConfiguration;
  relay: RelayKind;
}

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

/** Short-lived relay credentials from an endpoint, or null when there is none (404, 204, offline…). */
async function fetchCredentials(): Promise<RTCIceServer[] | null> {
  const url = env.VITE_TURN_CREDENTIALS_URL || new URL(`${env.BASE_URL}api/turn`, location.href).href;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 4000);
  try {
    const r = await fetch(url, { cache: 'no-store', signal: ctl.signal });
    if (!r.ok || r.status === 204 || !/json/.test(r.headers.get('content-type') ?? '')) return null;
    const j: unknown = await r.json();
    // Metered answers with an array, Cloudflare (via api/turn.js) with { iceServers }
    const list = Array.isArray(j) ? j : (j as { iceServers?: unknown })?.iceServers;
    const servers = Array.isArray(list) ? list.filter(isServer) : [];
    return servers.length ? servers : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** `?relay=1` forces every connection through the relay: a way to test the cross-network path from one network. */
const forceRelay = () => new URLSearchParams(location.search).get('relay') === '1';

export async function iceSetup(): Promise<IceSetup> {
  const policy: RTCIceTransportPolicy = forceRelay() ? 'relay' : 'all';
  if (env.VITE_ICE_SERVERS) return { config: { iceServers: JSON.parse(env.VITE_ICE_SERVERS), iceTransportPolicy: policy }, relay: 'custom' };
  const account = await fetchCredentials();
  if (account) return { config: { iceServers: [...STUN, ...account], iceTransportPolicy: policy }, relay: 'account' };
  const urls = env.VITE_TURN_URLS ? env.VITE_TURN_URLS.split(',').map((u) => u.trim()).filter(Boolean) : OPEN_RELAY_URLS;
  const relay = await sharedSecretCredentials(urls, env.VITE_TURN_SECRET || OPEN_RELAY_SECRET);
  return { config: { iceServers: [...STUN, relay], iceTransportPolicy: policy }, relay: env.VITE_TURN_URLS ? 'custom' : 'open-relay' };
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
