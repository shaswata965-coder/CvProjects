/// <reference types="vite/client" />
/** onnxruntime-web version; its WASM runtime is served from ort/<version>/ (see vite.config.ts). */
declare const __ORT_VERSION__: string;

interface ImportMetaEnv {
  /** Optional own PeerJS server for pairing, e.g. "https://peer.example.com:443/myapp" (default: the free PeerJS cloud). */
  readonly VITE_PEER_SERVER?: string;
  /** Optional fixed STUN/TURN servers as JSON RTCIceServer[]; replaces the built-in list (see src/share/ice.ts). */
  readonly VITE_ICE_SERVERS?: string;
  /** Optional URL that returns short-lived TURN credentials (RTCIceServer[] or { iceServers }), e.g. Metered's REST API. Default: this site's api/turn. */
  readonly VITE_TURN_CREDENTIALS_URL?: string;
  /** Optional own TURN server with a shared secret (coturn use-auth-secret): comma-separated turn:/turns: URLs… */
  readonly VITE_TURN_URLS?: string;
  /** …and its secret. Without a relay setting, only direct connections are possible (see src/share/ice.ts). */
  readonly VITE_TURN_SECRET?: string;
}
