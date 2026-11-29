import type { Peer, PeerOptions } from 'peerjs';

/**
 * Pairing goes through a PeerJS signalling server: the free PeerJS cloud
 * (0.peerjs.com) unless the build names another. It only relays the WebRTC
 * handshake; video and data then flow device to device (or, on networks that
 * block that, through a TURN relay, still end-to-end encrypted).
 */
export function peerOptions(): PeerOptions {
  const opts: PeerOptions = { debug: 1 };
  const server = import.meta.env.VITE_PEER_SERVER;
  if (server) {
    const u = new URL(server);
    opts.host = u.hostname;
    opts.secure = u.protocol === 'https:';
    opts.port = Number(u.port) || (opts.secure ? 443 : 80);
    opts.path = u.pathname || '/';
  }
  const ice = import.meta.env.VITE_ICE_SERVERS;
  if (ice) opts.config = { iceServers: JSON.parse(ice) as RTCIceServer[] };
  return opts;
}

export const pairingServer = () => (import.meta.env.VITE_PEER_SERVER ? new URL(import.meta.env.VITE_PEER_SERVER).host : '0.peerjs.com');

/** Loaded on demand: nothing network-related runs until the user shares or watches. */
export async function createPeer(id: string): Promise<Peer> {
  const { Peer } = await import('peerjs');
  return new Peer(id, peerOptions());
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
      return 'The direct connection between the devices failed.';
    case 'ssl-unavailable':
      return 'The pairing server needs a secure (https) page.';
    default:
      return err.message || String(err.type ?? 'Unknown error');
  }
}
