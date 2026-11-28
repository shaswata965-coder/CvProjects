import { gateP, type Classifier } from './classifier';
import { PHONE_LABELS, isPhoneLabel, type Detector } from './detector';
import type { Encoder, Encoded } from './encoder';
import type { Introspection } from './model';
import { occlusionBatch, squareRegion, type Prepared, type Preprocessor, type Region } from './preprocess';
import type { FrameSource } from './source';
import type { Box, ClassInfo, Detection, ScanState, ScoreResult } from './types';

const DETECT_INTERVAL = 1000 / 20; // run the detector at ≤ 20 Hz
const ENCODE_INTERVAL = 110; // and the image tower at ≤ ~9 Hz
const LOST_MS = 700; // drop the track after this long without a phone
const RESET_MS = 1600; // forget the running average after this long
const FALLBACK_MS = 1200; // auto mode: look at the centre if no phone was detected for this long
const DRIFT_RESET = 0.75; // cos(eₜ, eₜ₋₁) below this ⇒ a different view
export const EVIDENCE_GRID = 4;

// ── tiny typed event emitter ──────────────────────────────────────────────
type Handler<T> = (payload: T) => void;
export class Emitter<E extends Record<string, unknown>> {
  private handlers: { [K in keyof E]?: Handler<E[K]>[] } = {};
  on<K extends keyof E>(name: K, fn: Handler<E[K]>) {
    (this.handlers[name] ??= []).push(fn);
  }
  emit<K extends keyof E>(name: K, payload: E[K]) {
    this.handlers[name]?.forEach((fn) => fn(payload));
  }
}

/** Events per second over a sliding one-second window. */
export class RateMeter {
  private stamps: number[] = [];
  tick(t = performance.now()) {
    this.stamps.push(t);
    while (this.stamps.length && t - this.stamps[0] > 1000) this.stamps.shift();
  }
  get hz() {
    const n = this.stamps.length;
    if (n < 2) return 0;
    return ((n - 1) * 1000) / Math.max(this.stamps[n - 1] - this.stamps[0], 1);
  }
}

export interface Identification {
  cls: ClassInfo;
  index: number;
  /** P(model | it's a phone) */
  pModel: number;
  brand: string;
  pBrand: number;
  year: string | null;
  pYear: number;
  alternatives: { cls: ClassInfo; p: number }[];
}

export interface DetectEvent {
  t: number;
  ms: number;
  detections: Detection[];
  target: Detection | null;
  tracked: Box | null;
}
export interface CropEvent {
  t: number;
  prepared: Prepared;
}
export interface ScoreEvent {
  t: number;
  ms: number;
  result: ScoreResult;
  state: ScanState;
  id: Identification | null;
  /** Cosine between this embedding and the previous one — how steady the view is. */
  drift: number | null;
  /** Internal activations of the transformer for this frame. */
  intro: Introspection | null;
}
export interface EvidenceEvent {
  t: number;
  /** Encoder time spent on this map so far. */
  ms: number;
  grid: number;
  /** Drop in log-probability of the predicted class when each cell is hidden (NaN = not computed yet). */
  deltas: Float32Array;
  image: ImageData;
  classIdx: number;
  done: number;
  passes: number;
}

interface EvidenceJob {
  gen: number;
  grid: number;
  prepared: Prepared;
  classIdx: number;
  base: number;
  deltas: Float32Array;
  next: number;
  ms: number;
}

type Events = {
  detect: DetectEvent;
  crop: CropEvent;
  score: ScoreEvent;
  evidence: EvidenceEvent;
  state: ScanState;
  encodeStart: { t: number; kind: 'live' | 'evidence'; batch: number };
  /** The view changed (new phone, new source…): visuals tied to the old one should clear. */
  reset: void;
};

const iou = (a: Box, b: Box) => {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
};

/** Orchestrates camera → detector → crop → image tower → identification. */
export class Scanner {
  readonly events = new Emitter<Events>();
  mode: 'auto' | 'center' = 'auto';
  paused = false;
  state: ScanState = 'idle';
  tracked: Box | null = null;
  target: Detection | null = null;
  lastScore: ScoreEvent | null = null;
  readonly detectRate = new RateMeter();
  readonly encodeRate = new RateMeter();
  encodeMs = 0;
  detectMs = 0;

  private lastDetectAt = 0;
  private lastSeenAt = -Infinity;
  private lostAt = NaN;
  private lastEncodeAt = 0;
  private lastEvidenceAt = 0;
  private lastEncoded: { prepared: Prepared; raw: Float32Array; classIdx: number } | null = null;
  private job: EvidenceJob | null = null;
  private evidenceTurn = false;
  private recent: Float32Array[] = [];
  private prevEmbedding: Float32Array | null = null;
  private topHistory: number[] = [];
  /** Bumped on reset so results of in-flight work for an old view are dropped. */
  private generation = 0;

  constructor(
    private source: FrameSource,
    private detector: Detector,
    private encoder: Encoder,
    private classifier: Classifier,
    private pre: Preprocessor,
  ) {}

  /** Embeddings of the phone currently in view (used for teaching). */
  get recentEmbeddings() {
    return this.recent.slice(-6);
  }

  reset() {
    this.tracked = null;
    this.target = null;
    this.lastSeenAt = -Infinity;
    this.prevEmbedding = null;
    this.newView();
    this.setState(this.source.ready ? 'searching' : 'idle');
  }

  /** Forget everything tied to the phone that was in view. */
  private newView() {
    this.recent = [];
    this.refresh();
  }

  /** Re-derive results for the same view (e.g. after teaching changed the classifier). */
  refresh() {
    this.generation++;
    this.lastEncoded = null;
    this.job = null;
    this.lastEvidenceAt = 0;
    this.topHistory = [];
    this.classifier.reset();
    this.events.emit('reset', undefined);
  }

  tick(now: number) {
    if (this.paused || !this.source.ready) return;
    if (this.state === 'idle') this.setState('searching');

    // Detection runs on the main thread, so keep it to < ~40 % of the time.
    if (this.detector.ready && now - this.lastDetectAt >= Math.max(DETECT_INTERVAL, this.detectMs * 2.5)) this.detect(now);

    if (this.mode === 'auto' && this.tracked && now - this.lastSeenAt > LOST_MS) {
      // Drop the track; the centre fallback + "phone in view?" gate decide the state from here.
      this.tracked = null;
      this.target = null;
    }
    if (this.mode === 'auto' && this.lostAt !== this.lastSeenAt && !this.tracked && now - this.lastSeenAt > RESET_MS && this.lastEncoded) {
      this.lostAt = this.lastSeenAt; // once per lost track, not every frame of the fallback
      this.newView();
    }

    if (this.encoder.ready && !this.encoder.busy) {
      this.maybeStartEvidence(now);
      const region = this.region(now);
      // Live passes and evidence passes take turns, so the live view keeps
      // updating even on devices where the occlusion map takes seconds.
      this.evidenceTurn = !this.evidenceTurn;
      if (this.job && (this.evidenceTurn || !region)) void this.evidenceStep(now);
      else if (region && now - this.lastEncodeAt >= ENCODE_INTERVAL) void this.encode(now, region);
    }
  }

  /**
   * The square the image tower looks at: around the tracked phone, or the
   * centre. In auto mode the centre is also the fallback when the detector
   * hasn't found a phone for a while (it misses some angles and close-ups);
   * the zero-shot "phone in view?" gate then decides whether there is one.
   */
  region(now = performance.now()): Region | null {
    const { width: W, height: H } = this.source;
    if (!W || !H) return null;
    if (this.tracked) return squareRegion(this.tracked, W, H);
    if (this.mode === 'center' || (this.detector.ready && now - this.lastSeenAt > FALLBACK_MS)) return squareRegion(null, W, H);
    return null;
  }

  /** True while auto mode is looking at the centre because the detector found nothing. */
  get usingFallback() {
    return this.mode === 'auto' && !this.tracked;
  }

  private detect(now: number) {
    this.lastDetectAt = now;
    const { detections, ms } = this.detector.detect(this.source.element, this.source.width, this.source.height);
    this.detectRate.tick(now);
    this.detectMs = this.detectMs ? this.detectMs * 0.8 + ms * 0.2 : ms;
    const phones = detections.filter((d) => isPhoneLabel(d.label));
    let best: Detection | null = null;
    let bestScore = 0;
    for (const d of phones) {
      const s = d.score * PHONE_LABELS[d.label] * (this.tracked ? 1 + iou(d.box, this.tracked) : 1);
      if (s > bestScore) [best, bestScore] = [d, s];
    }
    if (best) {
      if (this.tracked && iou(best.box, this.tracked) < 0.05) {
        // A different phone (or the same one moved a lot): start over.
        this.recent = [];
        this.topHistory = [];
        this.classifier.reset();
        this.tracked = null;
      }
      const k = 0.55;
      this.tracked = this.tracked
        ? {
            x: this.tracked.x + (best.box.x - this.tracked.x) * k,
            y: this.tracked.y + (best.box.y - this.tracked.y) * k,
            w: this.tracked.w + (best.box.w - this.tracked.w) * k,
            h: this.tracked.h + (best.box.h - this.tracked.h) * k,
          }
        : { ...best.box };
      this.lastSeenAt = now;
      if (this.mode === 'auto' && this.state === 'searching') this.setState('analysing');
    }
    this.target = best;
    this.events.emit('detect', { t: now, ms, detections, target: best, tracked: this.tracked });
  }

  private async encode(now: number, region: Region) {
    this.lastEncodeAt = now;
    const gen = this.generation;
    const prepared = this.pre.run(this.source.element, region);
    this.events.emit('crop', { t: now, prepared });
    this.events.emit('encodeStart', { t: now, kind: 'live', batch: 1 });
    let out: Encoded;
    try {
      out = await this.encoder.encode(prepared.pixels.slice(), 1, true);
    } catch (e) {
      console.warn('encode failed', e);
      return;
    }
    if (this.paused || gen !== this.generation) return;
    this.encodeRate.tick();
    this.encodeMs = this.encodeMs ? this.encodeMs * 0.8 + out.ms * 0.2 : out.ms;
    const n = Math.hypot(...out.embeds) || 1;
    const drift = this.prevEmbedding ? this.prevEmbedding.reduce((s, v, i) => s + v * (out.embeds[i] / n), 0) : null;
    if (drift !== null && drift < DRIFT_RESET) this.newView();
    const result = this.classifier.score(out.embeds);
    this.prevEmbedding = result.embedding;

    const { state, id } = this.decide(result);
    if (state === 'identified' || state === 'analysing') {
      this.recent.push(result.embedding);
      if (this.recent.length > 12) this.recent.shift();
    }
    if (id) this.lastEncoded = { prepared, raw: out.embeds, classIdx: id.index };
    const ev: ScoreEvent = { t: performance.now(), ms: out.ms, result, state, id, drift, intro: out.intro };
    this.lastScore = ev;
    this.setState(state);
    this.events.emit('score', ev);
  }

  private decide(r: ScoreResult): { state: ScanState; id: Identification | null } {
    const cls = this.classifier.classes;
    // Maker first (both routes combined), then the most likely phone of that maker.
    const maker = r.brands[0];
    const top = r.order.find((i) => cls[i].brand === maker.key) ?? r.order[0];
    this.topHistory.push(top);
    if (this.topHistory.length > 5) this.topHistory.shift();

    const c = cls[top];
    const year = c.year ? String(c.year) : null;
    const id: Identification = {
      cls: c,
      index: top,
      pModel: r.smooth[top],
      brand: maker.key,
      pBrand: maker.p,
      year,
      pYear: r.years.find((y) => y.key === year)?.p ?? 0,
      alternatives: r.order
        .filter((i) => i !== top)
        .slice(0, 3)
        .map((i) => ({ cls: cls[i], p: r.smooth[i] })),
    };

    // In auto mode the detector vouches for presence; in centre mode the
    // zero-shot "is there a phone?" gate does.
    const vouched = this.mode === 'auto' && this.tracked !== null;
    if (!vouched && gateP(r.gates, 'presence', 'none') > 0.6) return { state: 'searching', id: null };
    if (gateP(r.gates, 'side', 'front') > 0.6) return { state: 'screen', id };
    const steady = this.topHistory.length >= 3 && this.topHistory.slice(-3).every((i) => i === top);
    return { state: steady && (id.pModel >= 0.2 || id.pBrand >= 0.6) ? 'identified' : 'analysing', id };
  }

  private maybeStartEvidence(now: number) {
    const src = this.lastEncoded;
    if (this.job || !src || (this.state !== 'identified' && this.state !== 'analysing')) return;
    // Slow devices (WASM without threads) get a coarser map, less often.
    if (now - this.lastEvidenceAt < Math.max(2500, this.encodeMs * 12)) return;
    const grid = this.encodeMs > 250 ? 3 : EVIDENCE_GRID;
    const cells = grid * grid;
    this.job = {
      gen: this.generation,
      grid,
      prepared: src.prepared,
      classIdx: src.classIdx,
      base: this.classifier.logProb(src.raw, src.classIdx),
      deltas: new Float32Array(cells).fill(NaN),
      next: 0,
      ms: 0,
    };
  }

  /**
   * Occlusion sensitivity for the current prediction, a chunk at a time:
   * each pass greys out one tile and measures how much log P(class) drops.
   */
  private async evidenceStep(now: number) {
    const job = this.job!;
    const cells = job.deltas.length;
    // Aim for ~120 ms of encoder time per chunk.
    const k = Math.max(1, Math.min(cells - job.next, Math.round(120 / Math.max(this.encodeMs, 1))));
    const ids = Array.from({ length: k }, (_, i) => job.next + i);
    job.next += k;
    this.events.emit('encodeStart', { t: now, kind: 'evidence', batch: k });
    let out: Encoded;
    try {
      out = await this.encoder.encode(occlusionBatch(job.prepared.pixels, this.pre.size, this.pre.grey, job.grid, ids), k);
    } catch (e) {
      console.warn('evidence failed', e);
      this.job = null;
      return;
    }
    if (job !== this.job || job.gen !== this.generation) return;
    const D = this.classifier.dims;
    ids.forEach((cell, n) => {
      job.deltas[cell] = job.base - this.classifier.logProb(out.embeds.subarray(n * D, (n + 1) * D), job.classIdx);
    });
    job.ms += out.ms;
    const done = job.next;
    if (done >= cells) {
      this.job = null;
      this.lastEvidenceAt = performance.now();
    }
    this.events.emit('evidence', {
      t: performance.now(),
      ms: job.ms,
      grid: job.grid,
      deltas: job.deltas,
      image: job.prepared.image,
      classIdx: job.classIdx,
      done,
      passes: cells,
    });
  }

  private setState(s: ScanState) {
    if (s === this.state) return;
    this.state = s;
    this.events.emit('state', s);
  }
}
