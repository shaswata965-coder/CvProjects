/// <reference types="vite/client" />
/** onnxruntime-web version; its WASM runtime is served from ort/<version>/ (see vite.config.ts). */
declare const __ORT_VERSION__: string;

interface ImportMetaEnv {
  /** Optional own PeerJS server for pairing, e.g. "https://peer.example.com:443/myapp" (default: the free PeerJS cloud). */
  readonly VITE_PEER_SERVER?: string;
  /** Optional STUN/TURN servers as JSON RTCIceServer[] (default: PeerJS's: Google STUN + PeerJS TURN). */
  readonly VITE_ICE_SERVERS?: string;
}
