import type { Peer, PeerOptions } from 'peerjs';
import { iceSetup, type RelayKind } from './ice';

/**
 * Pairing goes through a PeerJS signalling server: the free PeerJS cloud
 * (0.peerjs.com) unless the build names another. It only relays the WebRTC
 * handshake; video and data then flow device to device, or through a TURN
 * relay when the networks block that (see ice.ts), still end-to-end encrypted.
 */
function peerOptions(): PeerOptions {
  const opts: PeerOptions = { debug: 1 };
  const server = import.meta.env.VITE_PEER_SERVER;
  if (server) {
    const u = new URL(server);
    opts.host = u.hostname;
    opts.secure = u.protocol === 'https:';
    opts.port = Number(u.port) || (opts.secure ? 443 : 80);
    opts.path = u.pathname || '/';
  }
  return opts;
}

export const pairingServer = () => (import.meta.env.VITE_PEER_SERVER ? new URL(import.meta.env.VITE_PEER_SERVER).host : '0.peerjs.com');

const REFRESH_MS = 6 * 3600 * 1000; // relay credentials last 24 h; new connections get fresh ones

/** Loaded on demand: nothing network-related runs until the user shares or watches. */
export async function createPeer(id: string): Promise<{ peer: Peer; relay: RelayKind }> {
  const [{ Peer }, ice] = await Promise.all([import('peerjs'), iceSetup()]);
  // PeerJS would fall back to its own relays, which no longer exist: always pass ours
  const peer = new Peer(id, { ...peerOptions(), config: ice.config });
  // PeerJS reads options.config for every new connection
  const timer = window.setInterval(() => void iceSetup().then((s) => (peer.options.config = s.config)), REFRESH_MS);
  peer.on('close', () => clearInterval(timer));
  return { peer, relay: ice.relay };
}

/** A short, human message for a PeerJS error. */
export function describePeerError(err: { type?: string; message?: string }): string {
  switch (err.type) {
    case 'browser-incompatible':
      return 'This browser cannot make direct (WebRTC) connections.';
    case 'network':
    case 'socket-error':
    case 'socket-closed':
    case 'server-error':
    case 'disconnected':
      return `Can't reach the pairing server (${pairingServer()}). Check the internet connection; retrying…`;
    case 'peer-unavailable':
      return 'No phone is sharing with this code right now.';
    case 'webrtc':
      return 'The connection between the devices failed.';
    case 'ssl-unavailable':
      return 'The pairing server needs a secure (https) page.';
    default:
      return err.message || String(err.type ?? 'Unknown error');
  }
}
