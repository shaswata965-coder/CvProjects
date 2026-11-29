import { Classifier } from './classifier';
import type { ClassInfo } from './types';

/**
 * Few-shot training on live photos.
 *
 * The vision model stays frozen. For every phone the user labels we train a
 * tiny logistic-regression head on its image embeddings — 768 weights and a
 * bias, P(this phone | e) = σ(w·e + b) — with gradient descent, right here in
 * the browser.
 *
 * Positives: the captured photos (each also encoded mirrored, as augmentation).
 * Negatives: the user's other phones and "not this phone" captures, plus 275
 * synthetic "other phones": the catalogue's text prototypes shifted across the
 * image/text modality gap (t − mean(t) + mean(image)), so the head learns what
 * other phones look like without shipping anyone's photos.
 *
 * A trained phone only wins when P > 0.8. In an offline simulation (one photo
 * of a phone to train, another photo of the same phone to test, 1,200 photos
 * of other phones) this found the same phone 41% of the time vs 24% for the
 * earlier nearest-neighbour cache, and flagged 0.08% of other makers' phones.
 * Several live shots from different angles do much better than one photo.
 */

const STORE_KEY = 'phonelens.training.v1';
export const STEPS = 200;
const CHECK_STEPS = 80;
const LR = 0.05;
const L2 = 1e-3;
/** Logit offset so the gate opens at P = 0.8 (ln 4). */
export const GATE = Math.log(4);
const EMA = 0.35;
const MAX_SHOTS = 160;
export const NEGATIVE = '__negative';

export interface TrainLabel extends ClassInfo {
  /** Not in the catalogue: named by the user. */
  custom: boolean;
}

export interface Shot {
  id: string;
  label: string;
  /** L2-normalised embedding of the crop, and of its mirror image. */
  emb: Float32Array;
  flip: Float32Array | null;
  thumb: string;
  at: number;
}

export interface Head {
  label: string;
  w: Float32Array;
  b: number;
  loss: number[];
  /** Training examples classified correctly at the P > 0.5 boundary. */
  trainAcc: number;
  /** Leave-one-shot-out: each original shot left out, the head retrained, then tested on it (gate P > 0.8). */
  heldOut: { hit: number; n: number };
  /** Synthetic other-phone negatives that would open the gate. */
  falseAlarms: { hit: number; n: number };
  nPos: number;
  nNeg: number;
  ms: number;
  at: number;
}

export interface TrainProgress {
  label: string;
  phase: 'fit' | 'check';
  step: number;
  steps: number;
  loss: number;
  w: Float32Array;
  b: number;
}

export interface GateReading {
  label: string;
  /** Smoothed gate probability: > 0.5 means P(this phone) > 0.8. */
  p: number;
  /** This frame: w·e + b, and P = σ(w·e + b). */
  z: number;
  raw: number;
}

/** What the views read about trained phones: the local trainer, or a shared phone's copy. */
export interface TrainerView {
  readonly labels: ReadonlyMap<string, ClassInfo>;
  readonly heads: { readonly size: number };
  readonly shots: { readonly length: number };
  prob(label: string, e: ArrayLike<number>): number;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
};
export const normalize = (v: ArrayLike<number>) => {
  const n = Math.sqrt(dot(v, v)) || 1;
  return Float32Array.from(v, (x) => x / n);
};
const slug = (s: string) => s.toLowerCase().replace(/\+/g, ' plus').replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
const frame = () => new Promise<void>((r) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(() => r()) : setTimeout(r, 0)));

const toB64 = (a: Float32Array) => {
  const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
  return btoa(s);
};
const fromB64 = (s: string) => {
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
};

export class Trainer implements TrainerView {
  readonly labels = new Map<string, TrainLabel>();
  shots: Shot[] = [];
  readonly heads = new Map<string, Head>();
  /** Labels whose shots changed since their head was trained. */
  readonly stale = new Set<string>();
  training = false;
  onChange: () => void = () => {};
  private smooth = new Map<string, number>();
  private pseudo: Float32Array[] | null = null;
  private nextId = 1;

  constructor(private classifier: Classifier) {
    this.load();
  }

  // ── data ───────────────────────────────────────────────────────────────────

  /** Synthetic "other phone" embeddings: text prototypes shifted across the modality gap. */
  pseudoNegatives(): Float32Array[] {
    if (this.pseudo) return this.pseudo;
    const c = this.classifier;
    const D = c.dims, N = c.size;
    const muT = new Float32Array(D);
    for (let i = 0; i < N; i++) {
      const t = c.textRow(i);
      for (let k = 0; k < D; k++) muT[k] += t[k] / N;
    }
    const muI = c.imageMean ?? muT;
    this.pseudo = Array.from({ length: N }, (_, i) => {
      const t = c.textRow(i);
      return normalize(Array.from({ length: D }, (_, k) => t[k] - muT[k] + muI[k]));
    });
    return this.pseudo;
  }

  /** A catalogue phone if the name matches one, otherwise a new, user-named phone. */
  resolveLabel(name: string, brand?: string, year?: number | null): TrainLabel | null {
    const q = name.trim().toLowerCase();
    if (!q) return null;
    const hit = this.classifier.classes.find((c) => {
      const full = c.model.toLowerCase().startsWith(c.brand.toLowerCase()) ? c.model : `${c.brand} ${c.model}`;
      return full.toLowerCase() === q || c.model.toLowerCase() === q;
    });
    if (hit) return { ...hit, custom: false };
    const maker = brand?.trim() || 'Other';
    const model = name.trim().toLowerCase().startsWith(maker.toLowerCase() + ' ') ? name.trim().slice(maker.length + 1) : name.trim();
    return { id: `custom-${slug(`${maker} ${model}`)}`, brand: maker, model, year: year ?? null, look: null, xy: [0.5, 0.5], custom: true };
  }

  catalogIndex(label: string) {
    return this.classifier.classes.findIndex((c) => c.id === label);
  }

  shotsOf(label: string) {
    return this.shots.filter((s) => s.label === label);
  }

  addShot(label: TrainLabel | typeof NEGATIVE, emb: Float32Array, flip: Float32Array | null, thumb: string) {
    const id = typeof label === 'string' ? label : label.id;
    if (typeof label !== 'string' && !this.labels.has(id)) this.labels.set(id, label);
    this.shots.push({ id: `s${Date.now().toString(36)}${this.nextId++}`, label: id, emb, flip, thumb, at: Date.now() });
    if (this.shots.length > MAX_SHOTS) this.shots.splice(0, this.shots.length - MAX_SHOTS);
    this.markStale(id);
    this.save();
    this.onChange();
  }

  removeShot(id: string) {
    const s = this.shots.find((x) => x.id === id);
    if (!s) return;
    this.shots = this.shots.filter((x) => x.id !== id);
    this.markStale(s.label);
    if (s.label !== NEGATIVE && !this.shotsOf(s.label).length) {
      this.labels.delete(s.label);
      this.heads.delete(s.label);
      this.stale.delete(s.label);
    }
    this.save();
    this.onChange();
  }

  clear() {
    this.shots = [];
    this.labels.clear();
    this.heads.clear();
    this.stale.clear();
    this.smooth.clear();
    this.save();
    this.onChange();
  }

  private markStale(label: string) {
    // every head uses the other phones' shots as negatives, so any change affects all of them
    for (const l of this.labels.keys()) this.stale.add(l);
    if (label !== NEGATIVE) this.stale.add(label);
  }

  get needsTraining() {
    return [...this.labels.keys()].some((l) => this.stale.has(l) || !this.heads.has(l));
  }

  // ── training ───────────────────────────────────────────────────────────────

  private examples(label: string, skip?: string) {
    const pos: Float32Array[] = [];
    const neg: Float32Array[] = [];
    const own = this.catalogIndex(label);
    this.pseudoNegatives().forEach((v, i) => i !== own && neg.push(v));
    for (const s of this.shots) {
      if (s.id === skip) continue;
      const into = s.label === label ? pos : neg;
      into.push(s.emb);
      if (s.flip) into.push(s.flip);
    }
    return { pos, neg };
  }

  /** Class-balanced logistic regression with L2, optimised with Adam. */
  private async fit(pos: Float32Array[], neg: Float32Array[], steps: number, cb?: (step: number, loss: number, w: Float32Array, b: number) => void) {
    const D = this.classifier.dims;
    const X = [...pos, ...neg];
    const y = X.map((_, i) => (i < pos.length ? 1 : 0));
    const wt = X.map((_, i) => (i < pos.length ? 0.5 / pos.length : 0.5 / neg.length));
    const mp = new Float32Array(D), mn = new Float32Array(D);
    pos.forEach((v) => v.forEach((x, k) => (mp[k] += x / pos.length)));
    neg.forEach((v) => v.forEach((x, k) => (mn[k] += x / neg.length)));
    // start from the direction between the class means (a nearest-mean classifier)
    const w = Float32Array.from(mp, (x, k) => 10 * (x - mn[k]));
    let b = -dot(w, mp.map((x, k) => (x + mn[k]) / 2));
    const m = new Float32Array(D + 1), v = new Float32Array(D + 1), g = new Float32Array(D + 1);
    const loss: number[] = [];
    for (let t = 1; t <= steps; t++) {
      g.fill(0);
      let L = 0;
      for (let i = 0; i < X.length; i++) {
        const z = dot(w, X[i]) + b;
        const p = sigmoid(z);
        L -= wt[i] * (y[i] ? Math.log(p + 1e-9) : Math.log(1 - p + 1e-9));
        const e = (p - y[i]) * wt[i];
        const xi = X[i];
        for (let k = 0; k < D; k++) g[k] += e * xi[k];
        g[D] += e;
      }
      for (let k = 0; k < D; k++) {
        g[k] += L2 * w[k];
        L += 0.5 * L2 * w[k] * w[k];
      }
      loss.push(L);
      for (let k = 0; k <= D; k++) {
        m[k] = 0.9 * m[k] + 0.1 * g[k];
        v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
        const step = (LR * (m[k] / (1 - 0.9 ** t))) / (Math.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8);
        if (k < D) w[k] -= step;
        else b -= step;
      }
      if (cb && (t % 5 === 0 || t === steps)) {
        cb(t, L, w, b);
        await frame();
      }
    }
    return { w, b, loss };
  }

  /** Train (or retrain) one head per labelled phone. */
  async train(onProgress: (p: TrainProgress) => void = () => {}) {
    if (this.training) return;
    this.training = true;
    this.onChange();
    try {
      for (const label of [...this.labels.keys()]) {
        const t0 = performance.now();
        const { pos, neg } = this.examples(label);
        if (!pos.length) continue;
        const { w, b, loss } = await this.fit(pos, neg, STEPS, (step, L, ww, bb) =>
          onProgress({ label, phase: 'fit', step, steps: STEPS, loss: L, w: ww, b: bb }),
        );
        const correct = pos.filter((x) => dot(w, x) + b > 0).length + neg.filter((x) => dot(w, x) + b <= 0).length;
        const pseudo = this.pseudoNegatives().filter((_, i) => i !== this.catalogIndex(label));
        const falseAlarms = { hit: pseudo.filter((x) => dot(w, x) + b - GATE > 0).length, n: pseudo.length };
        // held-out check: leave each original shot out, retrain briefly, test on it
        const originals = this.shotsOf(label);
        const heldOut = { hit: 0, n: 0 };
        if (originals.length >= 3) {
          for (const [k, s] of originals.entries()) {
            const ex = this.examples(label, s.id);
            const fit = await this.fit(ex.pos, ex.neg, CHECK_STEPS);
            heldOut.n++;
            if (dot(fit.w, s.emb) + fit.b - GATE > 0) heldOut.hit++;
            onProgress({ label, phase: 'check', step: k + 1, steps: originals.length, loss: loss[loss.length - 1], w, b });
          }
        }
        this.heads.set(label, {
          label,
          w,
          b,
          loss,
          trainAcc: correct / (pos.length + neg.length),
          heldOut,
          falseAlarms,
          nPos: pos.length,
          nNeg: neg.length,
          ms: performance.now() - t0,
          at: Date.now(),
        });
        this.stale.delete(label);
      }
      this.smooth.clear();
      this.save();
    } finally {
      this.training = false;
      this.onChange();
    }
  }

  // ── inference ──────────────────────────────────────────────────────────────

  /** P(this phone | e) = σ(w·e + b) for a normalised embedding. */
  prob(label: string, e: ArrayLike<number>) {
    const h = this.heads.get(label);
    return h ? sigmoid(dot(h.w, e) + h.b) : 0;
  }

  /** w·e + b − ln 4: positive exactly when P(this phone) > 0.8. */
  gateLogit(label: string, e: ArrayLike<number>) {
    const h = this.heads.get(label);
    return h ? dot(h.w, e) + h.b - GATE : -Infinity;
  }

  /** Gate readings for a normalised embedding, smoothed over frames, best first. */
  evaluate(e: Float32Array): GateReading[] {
    const out: GateReading[] = [];
    for (const [label, h] of this.heads) {
      const z = dot(h.w, e) + h.b;
      const p = sigmoid(z - GATE);
      const prev = this.smooth.get(label);
      const s = prev === undefined ? p : (1 - EMA) * prev + EMA * p;
      this.smooth.set(label, s);
      out.push({ label, p: s, z, raw: sigmoid(z) });
    }
    return out.sort((a, b) => b.p - a.p);
  }

  resetSmoothing() {
    this.smooth.clear();
  }

  // ── persistence (this device only) ────────────────────────────────────────

  private get key() {
    return `${STORE_KEY}:${this.classifier.modelId}`;
  }

  private save() {
    try {
      localStorage.setItem(
        this.key,
        JSON.stringify({
          labels: [...this.labels.values()],
          shots: this.shots.map((s) => ({ ...s, emb: toB64(s.emb), flip: s.flip ? toB64(s.flip) : null })),
          heads: [...this.heads.values()].map((h) => ({ ...h, w: toB64(h.w), loss: h.loss.filter((_, i) => i % 4 === 0 || i === h.loss.length - 1) })),
          stale: [...this.stale],
        }),
      );
    } catch {
      /* storage full or unavailable — training still works for this session */
    }
  }

  private load() {
    try {
      const raw = localStorage.getItem(this.key);
      if (!raw) return;
      const d = JSON.parse(raw);
      for (const l of d.labels ?? []) this.labels.set(l.id, l);
      this.shots = (d.shots ?? []).map((s: Shot & { emb: string; flip: string | null }) => ({ ...s, emb: fromB64(s.emb), flip: s.flip ? fromB64(s.flip) : null }));
      for (const h of d.heads ?? []) this.heads.set(h.label, { ...h, w: fromB64(h.w) });
      for (const l of d.stale ?? []) this.stale.add(l);
    } catch {
      this.shots = [];
      this.labels.clear();
      this.heads.clear();
    }
  }
}
