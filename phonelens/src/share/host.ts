import type { DataConnection, MediaConnection, Peer } from 'peerjs';
import type { Introspection } from '../lib/model';
import type { CropEvent, DetectEvent, EvidenceEvent, Scanner, ScoreEvent } from '../lib/scanner';
import type { FrameSource } from '../lib/source';
import type { Trainer } from '../lib/trainer';
import { relayWorks, routeOf, type Route } from './ice';
import { createPeer, describePeerError } from './peer';
import {
  CONTROL_ACTIONS,
  DROPPABLE,
  MAX_VIEWERS,
  PROTOCOL,
  Reassembler,
  chunk,
  defang,
  encodeJpeg,
  half,
  newCode,
  pack,
  parseCode,
  peerIdFor,
  unpack,
  type ControlAction,
  type HostMsg,
  type HostStatus,
  type ViewerMsg,
} from './protocol';

const STORE = 'phonelens.share';
const STATUS_MS = 300; // how often the phone's status is compared and, if changed, sent
const HIGH_WATER = 1_000_000; // bytes queued for a viewer before its live frames are skipped
const MAX_BITRATE = 2_500_000; // per viewer, video
const FEED_FPS = 15; // photo / video-file sources are streamed through a canvas at this rate
const OPEN_TIMEOUT = 45_000; // a screen that hasn't connected by then is dropped (relayed connections take longer)
const CALL_RETRY = 3_000;
const LOST_MS = 8_000; // a screen whose connection has been down this long is dropped (frees its place)
const ROUTE_MS = 5_000; // how often each screen's route (direct / relayed) is checked

export type HostStatusInput = Omit<HostStatus, 'protocol' | 'viewers'>;
export type ShareState = 'off' | 'connecting' | 'ready';

export interface ViewerInfo {
  readonly id: string;
  /** What the screen calls itself ("Chrome on macOS"). */
  readonly name: string;
  readonly since: number;
  /** The data channel is open: the screen receives the scan. */
  readonly open: boolean;
  /** The video is flowing too. */
  readonly video: boolean;
  /** Straight between the devices, or through the relay (different networks that block a direct path). */
  readonly route: Route | null;
}

interface Viewer extends ViewerInfo {
  open: boolean;
  video: boolean;
  route: Route | null;
  routeAt: number;
  conn: DataConnection;
  call: MediaConnection | null;
  callTrack: MediaStreamTrack | null;
  nextCallAt: number;
  /** The occlusion run whose crop this screen already has. */
  evidenceJob: number;
  rx: Reassembler;
  timer: number;
  /** When its connection went down (0 = up). */
  lostAt: number;
}

const videoSender = (pc: RTCPeerConnection | undefined) =>
  pc?.getTransceivers().find((t) => t.receiver.track.kind === 'video' || t.sender.track?.kind === 'video')?.sender ?? null;

/**
 * The phone's side of a live share. Registers a pairing code with the
 * signalling server, then sends each screen that connects (up to
 * MAX_VIEWERS) the camera as a WebRTC video track and every scanner event
 * over a data channel, so the screen can show the same result and the same
 * "Inside the model" panel. Screens may send back a few controls.
 */
export class ShareHost {
  state: ShareState = 'off';
  code: string | null = null;
  /** Who provides the relay for screens on networks that block a direct path (null: none set up). */
  relay: string | null = null;
  /** Whether this phone can actually get an address on that relay. */
  relayCheck: 'none' | 'checking' | 'ok' | 'unreachable' | 'broken' = 'none';
  /** Why a relay that is set up gives no credentials (wrong key…). */
  relayError: string | null = null;
  /** Problem with the pairing server (sharing with screens already connected continues). */
  error: string | null = null;
  onChange: () => void = () => {};
  onControl: (action: ControlAction, from: ViewerInfo) => void = () => {};

  private peer: Peer | null = null;
  private readonly viewers = new Map<string, Viewer>();
  private sentStatus = '';
  private lastStatusAt = 0;
  private cropBusy = false;
  private evidenceImage: ImageData | null = null;
  private evidenceJob = 0;
  private evidenceJpeg: Promise<Uint8Array> | null = null;
  private feed: { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D; track: MediaStreamTrack; lastDraw: number } | null = null;
  private trainedTimer = 0;
  private retryTimer = 0;
  private attempts = 0;
  private resumed = false;

  constructor(
    private scanner: Scanner,
    private source: FrameSource,
    private trainer: Trainer,
    private status: () => HostStatusInput,
  ) {
    scanner.events.on('detect', (e) => this.onDetect(e));
    scanner.events.on('crop', (e) => this.onCrop(e));
    scanner.events.on('encodeStart', (e) => this.anyOpen && this.broadcast({ type: 'encodeStart', kind: e.kind, batch: e.batch }));
    scanner.events.on('score', (e) => this.onScore(e));
    scanner.events.on('evidence', (e) => this.onEvidence(e));
    scanner.events.on('state', (state) => this.anyOpen && this.broadcast({ type: 'state', state }));
    scanner.events.on('reset', () => this.anyOpen && this.broadcast({ type: 'reset' }));
  }

  /** The code this tab was sharing under before a reload, if it was still sharing. */
  static resumable(): string | null {
    try {
      const s = JSON.parse(sessionStorage.getItem(STORE) ?? 'null');
      return s?.active ? parseCode(s.code) : null;
    } catch {
      return null;
    }
  }

  private remember(active: boolean) {
    try {
      if (active && this.code) sessionStorage.setItem(STORE, JSON.stringify({ code: this.code, active }));
      else sessionStorage.removeItem(STORE);
    } catch {
      /* private mode: a reload just stops sharing */
    }
  }

  get active() {
    return this.state !== 'off';
  }

  get watchers(): ViewerInfo[] {
    return [...this.viewers.values()];
  }

  /** Screens currently receiving the scan. */
  get watching() {
    let n = 0;
    for (const v of this.viewers.values()) if (v.open) n++;
    return n;
  }

  private get anyOpen() {
    for (const v of this.viewers.values()) if (v.open) return true;
    return false;
  }

  // ── lifecycle ─────────────────────────────────────────────────────────────

  /** Start sharing: with the code from before a reload if there is one (so screens reconnect), else a new one. */
  async start() {
    if (this.state !== 'off') return;
    const previous = ShareHost.resumable();
    this.resumed = !!previous;
    this.code = previous ?? newCode();
    this.remember(true);
    this.state = 'connecting';
    this.error = null;
    this.attempts = 0;
    this.onChange();
    await this.connect();
  }

  private async connect() {
    const code = this.code!;
    let peer: Peer;
    try {
      let ice;
      ({ peer, ice } = await createPeer(peerIdFor(code)));
      this.relay = ice.relay;
      this.relayError = ice.relayError;
      this.relayCheck = ice.relayError ? 'broken' : ice.relay ? 'checking' : 'none';
      if (ice.relay && !ice.relayError)
        void relayWorks(ice.config).then((ok) => {
          if (this.peer !== peer && this.peer !== null) return;
          this.relayCheck = ok ? 'ok' : 'unreachable';
          this.onChange();
        });
    } catch (e) {
      this.error = `Sharing could not start: ${(e as Error).message}`;
      this.onChange();
      return;
    }
    if (this.state === 'off' || this.code !== code) {
      peer.destroy(); // stopped while the module was loading
      return;
    }
    this.peer = peer;
    peer.on('open', () => {
      if (this.peer !== peer) return;
      this.state = 'ready';
      this.error = null;
      this.attempts = 0;
      this.onChange();
    });
    peer.on('connection', (conn) => (this.peer === peer ? this.accept(conn) : conn.close()));
    peer.on('call', (call) => call.close()); // screens never send video
    peer.on('disconnected', () => {
      if (this.peer !== peer) return;
      this.state = 'connecting';
      this.onChange();
      this.retry(peer);
    });
    peer.on('close', () => this.peer === peer && this.retry(peer));
    peer.on('error', (err) => this.onPeerError(peer, err));
  }

  private onPeerError(peer: Peer, err: { type?: string; message?: string }) {
    if (this.peer !== peer) return;
    // problems with one screen's connection, not with sharing as a whole
    if (err.type === 'peer-unavailable' || err.type === 'webrtc' || err.type === 'disconnected') return;
    if (err.type === 'unavailable-id') {
      // After a reload the server may still hold this code for a few seconds; otherwise someone else has it.
      if (this.resumed && this.attempts < 4) {
        this.error = 'Taking back the sharing code…';
        this.onChange();
        this.retry(peer);
      } else {
        this.code = newCode();
        this.resumed = false;
        this.remember(true);
        this.peer = null;
        peer.destroy();
        void this.connect();
      }
      return;
    }
    this.error = describePeerError(err);
    this.onChange();
    if (err.type === 'browser-incompatible' || err.type === 'ssl-unavailable' || err.type === 'invalid-id' || err.type === 'invalid-key') return;
    this.retry(peer);
  }

  /** Reconnect to the pairing server, backing off. Screens already connected stay connected meanwhile. */
  private retry(peer: Peer) {
    clearTimeout(this.retryTimer);
    const delay = Math.min(15_000, 1500 * 2 ** this.attempts++);
    this.retryTimer = window.setTimeout(() => {
      if (this.peer !== peer || this.state === 'off') return;
      if (peer.destroyed) {
        this.peer = null;
        void this.connect();
      } else if (peer.disconnected) {
        try {
          peer.reconnect();
        } catch {
          this.peer = null;
          peer.destroy();
          void this.connect();
        }
      }
    }, delay);
  }

  /** Stop sharing: every screen is told, then disconnected. The next share gets a new code. */
  stop() {
    if (this.state === 'off') return;
    for (const v of this.viewers.values()) this.sendTo(v, pack({ type: 'bye', reason: 'stopped' }));
    const peer = this.peer;
    const viewers = [...this.viewers.values()];
    this.peer = null;
    this.viewers.clear();
    this.state = 'off';
    this.code = null;
    this.error = null;
    this.sentStatus = '';
    clearTimeout(this.retryTimer);
    clearTimeout(this.trainedTimer);
    this.remember(false);
    this.feed?.track.stop();
    this.feed = null;
    // give the goodbye a moment to arrive before closing
    setTimeout(() => {
      for (const v of viewers) {
        clearTimeout(v.timer);
        v.call?.close();
        v.conn.close();
      }
      peer?.destroy();
    }, 400);
    this.onChange();
  }

  /** New code: everyone watching is disconnected and the old link stops working. */
  async rotate() {
    this.stop();
    await this.start();
  }

  /** Disconnect one screen. */
  remove(id: string) {
    const v = this.viewers.get(id);
    if (!v) return;
    this.sendTo(v, pack({ type: 'bye', reason: 'removed' }));
    setTimeout(() => this.drop(v), 300);
  }

  // ── screens ───────────────────────────────────────────────────────────────

  private accept(conn: DataConnection) {
    const meta = conn.metadata as { name?: unknown } | undefined;
    const old = this.viewers.get(conn.peer);
    if (old) this.drop(old); // the same screen reconnecting
    const base = defang(typeof meta?.name === 'string' ? meta.name : '').slice(0, 40) || 'A screen';
    let name = base;
    for (let k = 2; [...this.viewers.values()].some((v) => v.name === name); k++) name = `${base} (${k})`;
    if (this.viewers.size >= MAX_VIEWERS) {
      conn.on('open', () => {
        for (const c of chunk(pack({ type: 'bye', reason: 'full' }))) conn.send(c);
        setTimeout(() => conn.close(), 500);
      });
      return;
    }
    const v: Viewer = {
      id: conn.peer,
      name,
      since: Date.now(),
      open: false,
      video: false,
      conn,
      call: null,
      callTrack: null,
      nextCallAt: 0,
      evidenceJob: -1,
      rx: new Reassembler(64 * 1024),
      timer: window.setTimeout(() => !v.open && this.drop(v), OPEN_TIMEOUT),
      lostAt: 0,
      route: null,
      routeAt: 0,
    };
    this.viewers.set(conn.peer, v);
    conn.on('open', () => {
      if (this.viewers.get(v.id) !== v) return;
      v.open = true;
      clearTimeout(v.timer);
      // bring the screen up to date straight away
      this.sendTo(v, pack(this.statusMsg()));
      this.sendTo(v, pack(this.trainedMsg()));
      const last = this.scanner.lastScore;
      if (last) this.sendTo(v, pack(this.scoreMsg(last)));
      this.sentStatus = ''; // the count of screens changed
      this.onChange();
    });
    conn.on('data', (d) => this.onViewerData(v, d));
    conn.on('close', () => this.drop(v));
    conn.on('error', () => this.drop(v));
    this.onChange();
  }

  private drop(v: Viewer) {
    if (this.viewers.get(v.id) !== v) return;
    this.viewers.delete(v.id);
    clearTimeout(v.timer);
    v.call?.close();
    v.conn.close();
    this.sentStatus = '';
    this.onChange();
  }

  private onViewerData(v: Viewer, d: unknown) {
    if (!(d instanceof ArrayBuffer)) return;
    let buf: ArrayBuffer | null;
    try {
      buf = v.rx.push(d);
    } catch {
      this.drop(v); // oversized: not a PhoneLens screen
      return;
    }
    if (!buf) return;
    let msg: ViewerMsg;
    try {
      msg = unpack<ViewerMsg>(buf);
    } catch {
      return;
    }
    if (msg?.type === 'control' && CONTROL_ACTIONS.includes(msg.action)) this.onControl(msg.action, v);
  }

  // ── sending ───────────────────────────────────────────────────────────────

  /** Sends one packed message; live frames are skipped for a screen that is falling behind. */
  private sendTo(v: Viewer, bytes: Uint8Array, droppable = false): boolean {
    if (!v.open) return false;
    const dc = v.conn.dataChannel;
    const queued = (v.conn as DataConnection & { bufferSize?: number }).bufferSize ?? 0; // PeerJS's own queue
    if (droppable && (!dc || dc.bufferedAmount > HIGH_WATER || queued > 0)) return false;
    try {
      for (const c of chunk(bytes)) v.conn.send(c);
      return true;
    } catch {
      return false;
    }
  }

  private broadcast(msg: HostMsg) {
    let bytes: Uint8Array | null = null;
    const droppable = DROPPABLE.has(msg.type);
    for (const v of this.viewers.values()) if (v.open) this.sendTo(v, (bytes ??= pack(msg)), droppable);
  }

  private statusMsg(): HostMsg {
    return { type: 'status', status: { ...this.status(), protocol: PROTOCOL, viewers: this.watching } };
  }

  private trainedMsg(): HostMsg {
    const t = this.trainer;
    return {
      type: 'trained',
      trained: {
        labels: [...t.labels.values()],
        heads: [...t.heads.values()].map((h) => ({ label: h.label, w: h.w, b: h.b })),
        shots: t.shots.length,
      },
    };
  }

  /** Call when the trained phones changed. */
  trainedChanged() {
    if (!this.anyOpen) return;
    clearTimeout(this.trainedTimer);
    this.trainedTimer = window.setTimeout(() => this.broadcast(this.trainedMsg()), 250);
  }

  // ── scanner events → screens ──────────────────────────────────────────────

  private onDetect(e: DetectEvent) {
    if (!this.anyOpen) return;
    this.broadcast({
      type: 'detect',
      ms: e.ms,
      hz: this.scanner.detectRate.hz,
      detections: e.detections,
      target: e.target,
      tracked: e.tracked,
      region: this.scanner.region(e.t),
    });
  }

  private onCrop(e: CropEvent) {
    if (!this.anyOpen || this.cropBusy) return;
    this.cropBusy = true;
    const { image, stats, region } = e.prepared;
    encodeJpeg(image, 0.78)
      .then((jpeg) => this.broadcast({ type: 'crop', jpeg, stats: { mean: stats.mean, std: stats.std }, region }))
      .catch(() => {})
      .finally(() => (this.cropBusy = false));
  }

  private scoreMsg(e: ScoreEvent): HostMsg {
    const r = e.result;
    const i = e.intro;
    // the transformer's internals travel as float16
    const intro = i && {
      layerAttn: half(i.layerAttn),
      headAttn: half(i.headAttn),
      rollout: half(i.rollout),
      layerEmbeds: half(i.layerEmbeds),
      tokenNorms: half(i.tokenNorms),
    };
    return {
      type: 'score',
      ms: e.ms,
      state: e.state,
      id: e.id,
      drift: e.drift,
      trained: e.trained,
      result: {
        raw: r.raw,
        embedding: r.embedding,
        rawNorm: r.rawNorm,
        sims: r.sims,
        logits: r.logits,
        probs: r.probs,
        smooth: r.smooth,
        order: r.order,
        brands: r.brands,
        brandsViaModels: r.brandsViaModels,
        brandsViaHead: r.brandsViaHead,
        years: r.years,
        gates: r.gates,
      },
      intro: intro as unknown as Introspection | null,
      region: this.scanner.region(),
    };
  }

  private onScore(e: ScoreEvent) {
    if (this.anyOpen) this.broadcast(this.scoreMsg(e));
  }

  private onEvidence(e: EvidenceEvent) {
    if (!this.anyOpen) return;
    if (e.image !== this.evidenceImage) {
      // a new occlusion run: its crop is encoded once and sent once to each screen
      this.evidenceImage = e.image;
      this.evidenceJob++;
      this.evidenceJpeg = encodeJpeg(e.image, 0.85);
    }
    const job = this.evidenceJob;
    const base = { type: 'evidence' as const, job, ms: e.ms, grid: e.grid, deltas: e.deltas.slice(), label: e.label, unit: e.unit, done: e.done, passes: e.passes };
    void this.evidenceJpeg!.then((jpeg) => {
      if (job !== this.evidenceJob) return;
      let plain: Uint8Array | null = null;
      let full: Uint8Array | null = null;
      for (const v of this.viewers.values()) {
        if (!v.open) continue;
        const needsImage = v.evidenceJob !== job;
        const bytes = needsImage ? (full ??= pack({ ...base, jpeg })) : (plain ??= pack(base));
        if (this.sendTo(v, bytes, true) && needsImage) v.evidenceJob = job;
      }
    }, () => {});
  }

  // ── video ─────────────────────────────────────────────────────────────────

  /**
   * What to send as video: the camera's own track, or for a photo / video
   * file a canvas copy of it.
   */
  private feedTrack(now: number): MediaStreamTrack | null {
    const s = this.source;
    if (s.kind === 'camera') {
      const t = s.track;
      return t && t.readyState === 'live' ? t : null;
    }
    if ((s.kind === 'image' || s.kind === 'video') && s.ready) {
      if (!this.feed) {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 2;
        const track = canvas.captureStream(FEED_FPS).getVideoTracks()[0];
        this.feed = { canvas, ctx: canvas.getContext('2d')!, track, lastDraw: 0 };
      }
      const f = this.feed;
      const k = Math.min(1, 1280 / Math.max(s.width, s.height));
      const w = Math.max(2, Math.round((s.width * k) / 2) * 2), h = Math.max(2, Math.round((s.height * k) / 2) * 2);
      if (f.canvas.width !== w || f.canvas.height !== h) {
        f.canvas.width = w;
        f.canvas.height = h;
        f.lastDraw = 0;
      }
      if (this.anyOpen && now - f.lastDraw >= 1000 / FEED_FPS) {
        f.lastDraw = now;
        f.ctx.drawImage(s.element, 0, 0, w, h);
      }
      return f.track;
    }
    return null;
  }

  /** Make sure a screen gets the current video: call it, or swap the track on its call. */
  private syncVideo(v: Viewer, track: MediaStreamTrack | null, now: number) {
    if (!v.open || !track || !this.peer?.open) return;
    if (!v.call) {
      if (now < v.nextCallAt) return;
      const call = this.peer.call(v.id, new MediaStream([track]), { metadata: { phonelens: PROTOCOL } });
      if (!call) {
        v.nextCallAt = now + CALL_RETRY;
        return;
      }
      v.call = call;
      v.callTrack = track;
      const ended = () => {
        if (v.call !== call) return;
        v.call = null;
        v.callTrack = null;
        v.video = false;
        v.nextCallAt = performance.now() + CALL_RETRY;
        this.onChange();
      };
      call.on('close', ended);
      call.on('error', ended);
      const pc = call.peerConnection;
      pc?.addEventListener('connectionstatechange', () => {
        if (v.call !== call) return;
        const up = pc.connectionState === 'connected';
        if (up !== v.video) {
          v.video = up;
          this.onChange();
        }
        if (up) void this.limitBitrate(pc);
      });
    } else if (v.callTrack !== track) {
      v.callTrack = track;
      const sender = videoSender(v.call.peerConnection);
      if (!sender) v.call.close();
      else sender.replaceTrack(track).catch(() => v.call?.close());
    }
  }

  private async limitBitrate(pc: RTCPeerConnection) {
    const sender = videoSender(pc);
    if (!sender) return;
    try {
      const p = sender.getParameters();
      if (!p.encodings?.length) p.encodings = [{}];
      p.encodings[0].maxBitrate = MAX_BITRATE;
      await sender.setParameters(p);
    } catch {
      /* not supported here: the browser's own congestion control still applies */
    }
  }

  /** Call once per animation frame. */
  tick(now: number) {
    if (this.state === 'off') return;
    const track = this.feedTrack(now);
    for (const v of this.viewers.values()) {
      // a screen that vanished without closing (tab killed, network gone): WebRTC alone takes ~30 s to say so
      const ice = v.open ? v.conn.peerConnection?.iceConnectionState : undefined;
      if (ice === 'disconnected' || ice === 'failed') {
        v.lostAt ||= now;
        if (now - v.lostAt > LOST_MS) {
          this.drop(v);
          continue;
        }
      } else v.lostAt = 0;
      if (v.open && now - v.routeAt > ROUTE_MS) {
        v.routeAt = now;
        void routeOf(v.conn.peerConnection).then((r) => {
          if (r && r !== v.route) {
            v.route = r;
            this.onChange();
          }
        });
      }
      this.syncVideo(v, track, now);
    }
    if (now - this.lastStatusAt >= STATUS_MS) {
      this.lastStatusAt = now;
      const msg = this.statusMsg();
      const json = JSON.stringify(msg);
      if (json !== this.sentStatus) {
        this.sentStatus = json;
        this.broadcast(msg);
      }
    }
  }
}
