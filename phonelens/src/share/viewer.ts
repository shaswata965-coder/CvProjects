import type { DataConnection, MediaConnection, Peer } from 'peerjs';
import type { ModelConfig } from '../lib/model';
import type { Region } from '../lib/preprocess';
import { Emitter, type ScanEvents, type ScanView, type ScoreEvent } from '../lib/scanner';
import type { Facing, SourceKind, SourceView } from '../lib/source';
import type { TrainerView } from '../lib/trainer';
import type { Box, ClassInfo, Detection, ScanState } from '../lib/types';
import { relayWorks, routeOf, type Route } from './ice';
import { createPeer, describePeerError } from './peer';
import { PROTOCOL, Reassembler, chunk, decodeJpeg, formatCode, pack, peerIdFor, unpack, type ControlAction, type HostMsg, type HostStatus, type TrainedState } from './protocol';

const OPEN_TIMEOUT = 30_000; // relayed connections (different networks) can take a while
const LOST_MS = 8_000; // the phone's connection down this long: reconnect rather than wait ~30 s for WebRTC to give up

/** The phone's scanner, as seen from a watching screen: fed by the phone's messages. */
export class RemoteScanner implements ScanView {
  readonly events = new Emitter<ScanEvents>();
  mode: 'auto' | 'center' = 'auto';
  paused = false;
  state: ScanState = 'idle';
  tracked: Box | null = null;
  target: Detection | null = null;
  lastScore: ScoreEvent | null = null;
  readonly detectRate = { hz: 0 };
  private _region: Region | null = null;

  region() {
    return this._region;
  }

  setRegion(r: Region | null) {
    this._region = r;
  }

  setState(s: ScanState) {
    if (s === this.state) return;
    this.state = s;
    this.events.emit('state', s);
  }

  /** The phone went away: nothing to show any more. */
  clear() {
    this.tracked = this.target = this._region = null;
    this.lastScore = null;
    this.setState('idle');
  }
}

/** The phone's camera, as received over WebRTC. */
export class RemoteSource implements SourceView {
  kind: SourceKind = 'none';
  facing: Facing = 'environment';
  mirrored = false;
  frameSize: [number, number] = [0, 0];

  constructor(readonly video: HTMLVideoElement) {}

  get element() {
    return this.video;
  }
  get width() {
    return this.video.videoWidth;
  }
  get height() {
    return this.video.videoHeight;
  }
  get ready() {
    return this.kind !== 'none' && this.video.readyState >= 2 && this.video.videoWidth > 0;
  }
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** The phone's trained phones: their classifier heads, so the logit lens can apply them per layer. */
export class RemoteTrainer implements TrainerView {
  readonly labels = new Map<string, ClassInfo>();
  readonly heads = new Map<string, { w: Float32Array; b: number }>();
  shots = { length: 0 };

  update(t: TrainedState) {
    this.labels.clear();
    this.heads.clear();
    for (const l of t.labels ?? []) if (l && typeof l.id === 'string') this.labels.set(l.id, l);
    for (const h of t.heads ?? []) if (h?.w instanceof Float32Array && typeof h.b === 'number') this.heads.set(h.label, { w: h.w, b: h.b });
    this.shots = { length: Number(t.shots) || 0 };
  }

  prob(label: string, e: ArrayLike<number>) {
    const h = this.heads.get(label);
    if (!h) return 0;
    let z = h.b;
    for (let k = 0; k < h.w.length; k++) z += h.w[k] * e[k];
    return sigmoid(z);
  }
}

/** "Chrome on Mac" — how this screen introduces itself to the phone. */
function deviceName() {
  const ua = navigator.userAgent;
  const browser = /Edg\//.test(ua) ? 'Edge' : /OPR\//.test(ua) ? 'Opera' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  if (/SMART-TV|SmartTV|Tizen|Web0S|webOS|BRAVIA|GoogleTV|Android TV|AFT[A-Z]/i.test(ua)) return `${browser} on a TV`;
  const os = /iPad/.test(ua)
    ? 'iPad'
    : /iPhone/.test(ua)
      ? 'iPhone'
      : /Android/.test(ua)
        ? /Mobile/.test(ua)
          ? 'Android phone'
          : 'Android tablet'
        : /Mac OS X/.test(ua)
          ? 'Mac'
          : /Windows/.test(ua)
            ? 'Windows'
            : /CrOS/.test(ua)
              ? 'Chromebook'
              : /Linux/.test(ua)
                ? 'Linux'
                : '';
  return os ? `${browser} on ${os}` : browser;
}

export type WatchState =
  /** reaching the pairing server or the phone */
  | 'connecting'
  /** connected; the phone hasn't started its camera (or a photo) yet */
  | 'waiting'
  | 'watching'
  /** the phone stopped sharing or removed this screen */
  | 'ended';

/**
 * A screen watching a phone's scan: connects to the phone's code, receives its
 * video and events, and replays them through a RemoteScanner so the same live
 * view and "Inside the model" panel can render them.
 */
export class ShareViewer {
  state: WatchState = 'connecting';
  /** What's going on, for people ("Waiting for the phone…"). */
  message = '';
  /** Set when something is wrong (version mismatch, failed connection…). */
  problem: string | null = null;
  status: HostStatus | null = null;
  /** Straight between the devices, or through the relay. */
  route: Route | null = null;
  /** Who provides the relay (null: none set up), and whether this screen can reach it. */
  relay: string | null = null;
  relayCheck: 'none' | 'checking' | 'ok' | 'unreachable' | 'broken' = 'none';
  relayError: string | null = null;
  readonly scanner = new RemoteScanner();
  readonly source: RemoteSource;
  readonly trainer = new RemoteTrainer();
  onChange: () => void = () => {};
  onTrained: () => void = () => {};
  /** The phone started a new source: visuals of the old one should clear. */
  onNewSource: () => void = () => {};

  private peer: Peer | null = null;
  private conn: DataConnection | null = null;
  private call: MediaConnection | null = null;
  private rx = new Reassembler();
  private retryTimer = 0;
  private attempts = 0;
  private epoch = -1;
  private evidence: { job: number; image: Promise<ImageData> } | null = null;
  private readonly hostId: string;

  constructor(
    readonly code: string,
    video: HTMLVideoElement,
    private cfg: ModelConfig,
  ) {
    this.source = new RemoteSource(video);
    this.hostId = peerIdFor(code);
    this.message = `Connecting to the phone sharing ${formatCode(code)}…`;
  }

  async start() {
    let peer: Peer;
    try {
      const rnd = Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, '0')).join('');
      let ice;
      ({ peer, ice } = await createPeer(`phonelens-v1-w-${rnd}`));
      if (!this.relay) {
        this.relay = ice.relay;
        this.relayError = ice.relayError;
        this.relayCheck = ice.relayError ? 'broken' : ice.relay ? 'checking' : 'none';
        if (ice.relay && !ice.relayError)
          void relayWorks(ice.config).then((ok) => {
            this.relayCheck = ok ? 'ok' : 'unreachable';
            this.onChange();
          });
      }
    } catch (e) {
      this.set('connecting', 'Could not start.', `Watching could not start: ${(e as Error).message}`);
      return;
    }
    this.peer = peer;
    this.set('connecting', 'Reaching the pairing server…', undefined);
    peer.on('open', () => {
      this.attempts = 0;
      if (!this.conn) this.connect();
    });
    peer.on('call', (call) => this.onCall(call));
    peer.on('disconnected', () => this.retry(2000));
    peer.on('close', () => {
      if (this.peer === peer && this.state !== 'ended') this.restart();
    });
    peer.on('error', (err) => {
      if (this.state === 'ended') return;
      if (err.type === 'peer-unavailable') {
        // the phone isn't registered under this code (not sharing yet, or reloading)
        this.conn?.close();
        this.conn = null;
        this.set(
          'connecting',
          `Waiting for the phone: on it, press “Share live”. Code ${formatCode(this.code)}.`,
          this.attempts > 3 ? 'No phone is sharing with this code right now. Check the code, or start sharing on the phone again.' : null,
        );
        this.retry(3000);
      } else {
        this.set(this.state, this.message, describePeerError(err));
        this.retry(4000);
      }
    });
  }

  /** The Peer itself was destroyed (fatal server error): make a new one. */
  private restart() {
    this.peer = null;
    this.conn = null;
    clearTimeout(this.retryTimer);
    this.retryTimer = window.setTimeout(() => void this.start(), Math.min(15_000, 2000 * 2 ** this.attempts++));
  }

  private retry(delay: number) {
    if (this.state === 'ended') return;
    clearTimeout(this.retryTimer);
    this.retryTimer = window.setTimeout(
      () => {
        const peer = this.peer;
        if (!peer || this.state === 'ended') return;
        if (peer.destroyed) return this.restart();
        if (peer.disconnected) {
          try {
            peer.reconnect(); // 'open' connects again
          } catch {
            this.restart();
          }
          return;
        }
        if (!this.conn) this.connect();
      },
      Math.min(15_000, delay * 1.4 ** this.attempts++),
    );
  }

  private connect() {
    const peer = this.peer;
    if (!peer || peer.disconnected || this.state === 'ended') return;
    const conn = peer.connect(this.hostId, { serialization: 'raw', reliable: true, metadata: { name: deviceName(), protocol: PROTOCOL } });
    if (!conn) return this.retry(3000);
    this.conn = conn;
    this.rx = new Reassembler();
    const started = performance.now();
    let found = false; // the phone answered: the devices are now looking for a route
    this.set('connecting', 'Looking for the phone…', undefined);
    const failed = () => {
      // never got through: say why, rather than "lost"
      clearTimeout(timer);
      clearInterval(watchdog);
      if (this.conn !== conn) return;
      this.conn = null;
      conn.close();
      if (this.state === 'ended') return;
      this.set('connecting', found ? 'Found the phone, but could not connect to it. Retrying…' : 'The phone did not answer. Retrying…', found ? this.noRoute() : null);
      this.retry(2000);
    };
    const timer = window.setTimeout(() => !conn.open && failed(), OPEN_TIMEOUT);
    let lostAt = 0;
    const watchdog = window.setInterval(() => {
      if (this.conn !== conn) return clearInterval(watchdog);
      const ice = conn.peerConnection?.iceConnectionState;
      if (!conn.open) {
        if (ice === 'failed') return failed();
        // the phone's answer arrived: it was found, whatever happens to the route
        if ((conn.peerConnection?.remoteDescription || ice === 'checking') && !found) {
          found = true;
          this.set('connecting', 'Found the phone. Connecting the two devices…', undefined);
        } else if (found && performance.now() - started > 12_000 && this.message.startsWith('Found the phone.'))
          this.set('connecting', 'Found the phone. Still connecting: a direct route seems blocked, trying the relay…', undefined);
        return;
      }
      if (ice === 'disconnected' || ice === 'failed') {
        lostAt ||= performance.now();
        if (performance.now() - lostAt > LOST_MS) lost();
      } else lostAt = 0;
      void routeOf(conn.peerConnection).then((r) => {
        if (r && r !== this.route && this.conn === conn) {
          this.route = r;
          this.onChange();
        }
      });
    }, 1000);
    conn.on('open', () => {
      clearTimeout(timer);
      this.attempts = 0;
      this.set('waiting', 'Connected. Waiting for the phone’s camera…', null);
    });
    conn.on('data', (d) => this.onData(d));
    const lost = () => {
      if (!conn.open && this.conn === conn) return failed();
      clearTimeout(timer);
      clearInterval(watchdog);
      if (this.conn !== conn) return;
      this.conn = null;
      conn.close();
      if (this.state === 'ended') return;
      this.dropMedia();
      this.scanner.clear();
      this.set('connecting', 'Lost the connection to the phone. Reconnecting…', null);
      this.retry(1500);
    };
    conn.on('close', lost);
    conn.on('error', lost);
  }

  /** Why two devices that found each other could not connect. */
  private noRoute(): string {
    if (!this.relay)
      return 'These two networks block a direct connection, and no relay server is set up for this site, so they cannot connect. Use the same network, or set up a relay (README → “Different networks”).';
    if (this.relayCheck === 'broken') return `A direct connection is blocked, and the relay server (${this.relay}) is set up but not working: ${this.relayError}`;
    if (this.relayCheck === 'unreachable') return `A direct connection is blocked, and this screen cannot reach the relay server (${this.relay}). Check the relay's setup.`;
    return `Neither a direct route nor the relay (${this.relay}) worked this time.`;
  }

  private onCall(call: MediaConnection) {
    if (call.peer !== this.hostId || this.state === 'ended') {
      call.close();
      return;
    }
    this.call?.close();
    this.call = call;
    call.on('stream', (stream) => {
      if (this.call !== call) return;
      const v = this.source.video;
      v.srcObject = stream;
      v.muted = true;
      if (!this.scanner.paused) v.play().catch(() => {});
      this.onChange();
    });
    call.on('close', () => {
      if (this.call === call) this.call = null;
    });
    call.answer(); // receive only
  }

  private set(state: WatchState, message: string, problem: string | null | undefined) {
    this.state = state;
    this.message = message;
    if (problem !== undefined) this.problem = problem;
    this.onChange();
  }

  /** Ask the phone to freeze, resume, switch mode or flip its camera. */
  send(action: ControlAction) {
    const conn = this.conn;
    if (!conn?.open) return false;
    for (const c of chunk(pack({ type: 'control', action }))) conn.send(c);
    return true;
  }

  /** Stop watching (the phone sees this screen leave). */
  leave() {
    this.state = 'ended';
    clearTimeout(this.retryTimer);
    this.dropMedia();
    this.conn?.close();
    this.peer?.destroy();
  }

  /** Let go of the phone's video, so no view keeps drawing a dead stream. */
  private dropMedia() {
    this.call?.close();
    this.call = null;
    this.source.kind = 'none';
    this.source.video.srcObject = null;
  }

  // ── messages from the phone ───────────────────────────────────────────────

  private onData(d: unknown) {
    if (!(d instanceof ArrayBuffer)) return;
    let msg: HostMsg;
    try {
      const buf = this.rx.push(d);
      if (!buf) return;
      msg = unpack<HostMsg>(buf);
    } catch (e) {
      console.warn('share: bad message', e);
      return;
    }
    try {
      this.handle(msg);
    } catch (e) {
      console.warn('share: could not show', msg.type, e);
    }
  }

  private handle(msg: HostMsg) {
    const s = this.scanner;
    const now = performance.now();
    switch (msg.type) {
      case 'status':
        return this.applyStatus(msg.status);
      case 'detect':
        s.tracked = msg.tracked;
        s.target = msg.target;
        s.setRegion(msg.region);
        s.detectRate.hz = msg.hz;
        s.events.emit('detect', { t: now, ms: msg.ms, detections: msg.detections, target: msg.target, tracked: msg.tracked });
        return;
      case 'crop': {
        const { size, mean, std } = this.cfg;
        void decodeJpeg(msg.jpeg, size).then((image) => {
          // the normalised tensor, as the phone's preprocessor made it (from the slightly lossy JPEG)
          const P = size * size, d = image.data, pixels = new Float32Array(3 * P);
          for (let i = 0; i < P; i++) for (let c = 0; c < 3; c++) pixels[c * P + i] = (d[i * 4 + c] / 255 - mean[c]) / std[c];
          const hist: [Uint32Array, Uint32Array, Uint32Array] = [new Uint32Array(32), new Uint32Array(32), new Uint32Array(32)];
          s.events.emit('crop', { t: performance.now(), prepared: { pixels, image, stats: { ...msg.stats, hist }, region: msg.region } });
        }, () => {});
        return;
      }
      case 'encodeStart':
        s.events.emit('encodeStart', { t: now, kind: msg.kind, batch: msg.batch });
        return;
      case 'score': {
        const ev: ScoreEvent = { t: now, ms: msg.ms, result: msg.result, state: msg.state, id: msg.id, drift: msg.drift, intro: msg.intro, trained: msg.trained ?? [] };
        s.lastScore = ev;
        s.setRegion(msg.region);
        s.setState(msg.state);
        s.events.emit('score', ev);
        return;
      }
      case 'evidence': {
        if (msg.jpeg) this.evidence = { job: msg.job, image: decodeJpeg(msg.jpeg, this.cfg.size) };
        const ev = this.evidence;
        if (!ev || ev.job !== msg.job) return; // its crop hasn't arrived (skipped while busy): wait for the next run
        void ev.image.then((image) => {
          if (this.evidence !== ev) return;
          s.events.emit('evidence', { t: performance.now(), ms: msg.ms, grid: msg.grid, deltas: msg.deltas, image, label: msg.label, unit: msg.unit, done: msg.done, passes: msg.passes });
        }, () => {});
        return;
      }
      case 'state':
        return s.setState(msg.state);
      case 'reset':
        s.events.emit('reset', undefined);
        return;
      case 'trained':
        this.trainer.update(msg.trained);
        this.onTrained();
        return;
      case 'bye':
        this.leave();
        this.scanner.clear();
        this.set(
          'ended',
          msg.reason === 'full'
            ? 'This phone is already shared with the most screens it allows (4).'
            : msg.reason === 'removed'
              ? 'The phone removed this screen.'
              : 'The phone stopped sharing.',
          null,
        );
        return;
    }
  }

  private applyStatus(st: HostStatus) {
    if (st.protocol !== PROTOCOL || st.modelId !== this.cfg.id) {
      this.problem = 'The phone runs a different version of PhoneLens. Reload the page on both devices.';
    }
    this.status = st;
    const src = this.source;
    src.kind = st.source.kind;
    src.facing = st.source.facing;
    src.mirrored = st.source.mirrored;
    src.frameSize = [st.source.w, st.source.h];
    if (st.source.epoch !== this.epoch) {
      this.epoch = st.source.epoch;
      this.onNewSource();
    }
    const s = this.scanner;
    s.mode = st.mode;
    s.paused = st.paused;
    s.setState(st.state);
    const live = st.source.kind !== 'none';
    this.set(live ? 'watching' : 'waiting', live ? 'Live' : 'Connected. Waiting for the phone to start its camera…', undefined);
  }
}
