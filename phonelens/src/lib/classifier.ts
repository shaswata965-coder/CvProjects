import type { ClassInfo, EmbeddingMeta, GateInfo, GateResult, Marginal, ScoreResult } from './types';

const MEMORY_KEY = 'phonelens.memory.v1';
/** Tip-Adapter style cache: logit boost = ALPHA · exp(-BETA · (1 − cos)). */
const ALPHA = 7;
const BETA = 9;
/** Weight of the newest frame in the running probability average. */
const EMA = 0.35;

interface Shot {
  cls: string;
  emb: Float32Array;
}

/**
 * Zero-shot identification head.
 *
 * The image embedding is compared (cosine) with one text prototype per phone,
 * scaled by CLIP's learned logit scale (100) and soft-maxed. The same
 * embedding also answers two small yes/no "gates" (is there a phone? which
 * side is visible?). Optionally, embeddings the user "taught" act as a
 * nearest-neighbour cache that adds evidence for their class.
 */
export class Classifier {
  readonly classes: ClassInfo[];
  readonly gates: GateInfo[];
  readonly dims: number;
  readonly logitScale: number;
  readonly modelId: string;
  private readonly W: Float32Array;
  private readonly rows: number;
  private smooth: Float32Array;
  private gateSmooth: Float32Array[];
  private shots: Shot[] = [];

  private constructor(meta: EmbeddingMeta, W: Float32Array) {
    this.classes = meta.classes;
    this.gates = meta.gates;
    this.dims = meta.dims;
    this.rows = meta.rows;
    this.logitScale = meta.logitScale;
    this.modelId = meta.model;
    this.W = W;
    if (W.length !== this.rows * this.dims) throw new Error('Embedding file does not match its metadata');
    this.smooth = new Float32Array(this.classes.length);
    this.gateSmooth = this.gates.map((g) => new Float32Array(g.options.length));
    this.loadMemory();
  }

  static async load(base: string): Promise<Classifier> {
    const [meta, bin] = await Promise.all([
      fetch(`${base}.json`).then((r) => {
        if (!r.ok) throw new Error(`Could not load ${base}.json`);
        return r.json() as Promise<EmbeddingMeta>;
      }),
      fetch(`${base}.bin`).then((r) => {
        if (!r.ok) throw new Error(`Could not load ${base}.bin`);
        return r.arrayBuffer();
      }),
    ]);
    return new Classifier(meta, new Float32Array(bin));
  }

  get size() {
    return this.classes.length;
  }

  /** Forget the running average (e.g. when a different phone shows up). */
  reset() {
    this.smooth.fill(0);
    this.gateSmooth.forEach((g) => g.fill(0));
  }

  private dot(row: number, e: Float32Array) {
    const { dims: D, W } = this;
    let s = 0;
    const o = row * D;
    for (let k = 0; k < D; k++) s += W[o + k] * e[k];
    return s;
  }

  /** Embedding → cosine similarities → logits (shared by live scoring and the evidence map). */
  private forward(raw: Float32Array) {
    const D = this.dims;
    let n = 0;
    for (let k = 0; k < D; k++) n += raw[k] * raw[k];
    const rawNorm = Math.sqrt(n) || 1;
    const embedding = new Float32Array(D);
    for (let k = 0; k < D; k++) embedding[k] = raw[k] / rawNorm;

    const N = this.size;
    const sims = new Float32Array(N);
    for (let i = 0; i < N; i++) sims[i] = this.dot(i, embedding);
    const memory = this.memoryLogits(embedding);
    const logits = new Float32Array(N);
    for (let i = 0; i < N; i++) logits[i] = this.logitScale * sims[i] + memory[i];
    return { embedding, rawNorm, sims, memory, logits };
  }

  private static softmax(logits: ArrayLike<number>) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
    const out = new Float32Array(logits.length);
    let z = 0;
    for (let i = 0; i < logits.length; i++) z += out[i] = Math.exp(logits[i] - max);
    for (let i = 0; i < out.length; i++) out[i] /= z;
    return out;
  }

  /** Log-probabilities for one embedding, without touching the running average. */
  logProbs(raw: Float32Array): Float32Array {
    return Classifier.softmax(this.forward(raw).logits).map((p) => Math.log(Math.max(p, 1e-30)));
  }

  score(raw: Float32Array): ScoreResult {
    const N = this.size;
    const { embedding, rawNorm, sims, memory, logits } = this.forward(raw);
    const probs = Classifier.softmax(logits);

    const fresh = this.smooth.every((v) => v === 0);
    for (let i = 0; i < N; i++) this.smooth[i] = fresh ? probs[i] : (1 - EMA) * this.smooth[i] + EMA * probs[i];
    const smooth = this.smooth.slice();
    const order = [...smooth.keys()].sort((a, b) => smooth[b] - smooth[a]);

    const brand = new Map<string, number>();
    const year = new Map<string, number>();
    this.classes.forEach((c, i) => {
      brand.set(c.brand, (brand.get(c.brand) ?? 0) + smooth[i]);
      if (c.year) year.set(String(c.year), (year.get(String(c.year)) ?? 0) + smooth[i]);
    });
    const sorted = (m: Map<string, number>): Marginal[] => [...m].map(([key, p]) => ({ key, p })).sort((a, b) => b.p - a.p);

    const gates: GateResult[] = this.gates.map((g, gi) => {
      const gs = g.options.map((o) => this.dot(o.row, embedding));
      const p = Classifier.softmax(gs.map((s) => this.logitScale * s));
      const acc = this.gateSmooth[gi];
      const first = acc.every((v) => v === 0);
      p.forEach((v, k) => (acc[k] = first ? v : (1 - EMA) * acc[k] + EMA * v));
      return { id: g.id, question: g.question, options: g.options.map((o, k) => ({ id: o.id, label: o.label, sim: gs[k], p: acc[k] })) };
    });

    return { raw, embedding, rawNorm, sims, memory, logits, probs, smooth, order, brands: sorted(brand), years: sorted(year), gates };
  }

  // ── Teaching (few-shot cache) ────────────────────────────────────────────

  private memoryLogits(e: Float32Array): Float32Array {
    const out = new Float32Array(this.size);
    if (!this.shots.length) return out;
    const best = new Map<string, number>();
    for (const s of this.shots) {
      let c = 0;
      for (let k = 0; k < this.dims; k++) c += s.emb[k] * e[k];
      const a = Math.exp(-BETA * (1 - c));
      if (a > (best.get(s.cls) ?? 0)) best.set(s.cls, a);
    }
    this.classes.forEach((c, i) => {
      const a = best.get(c.id);
      if (a) out[i] = ALPHA * a;
    });
    return out;
  }

  teach(classId: string, embeddings: Float32Array[]) {
    for (const emb of embeddings) this.shots.push({ cls: classId, emb });
    if (this.shots.length > 120) this.shots.splice(0, this.shots.length - 120);
    this.reset();
    this.saveMemory();
  }

  forget() {
    this.shots = [];
    this.reset();
    this.saveMemory();
  }

  get taughtCount() {
    return this.shots.length;
  }

  get taughtClasses() {
    return new Set(this.shots.map((s) => s.cls)).size;
  }

  private saveMemory() {
    try {
      const data = this.shots.map((s) => ({ c: s.cls, e: Array.from(s.emb, (v) => +v.toFixed(5)) }));
      localStorage.setItem(`${MEMORY_KEY}:${this.modelId}`, JSON.stringify(data));
    } catch {
      /* storage unavailable — memory just won't persist */
    }
  }

  private loadMemory() {
    try {
      const raw = localStorage.getItem(`${MEMORY_KEY}:${this.modelId}`);
      if (!raw) return;
      const ids = new Set(this.classes.map((c) => c.id));
      this.shots = (JSON.parse(raw) as { c: string; e: number[] }[])
        .filter((s) => ids.has(s.c) && s.e.length === this.dims)
        .map((s) => ({ cls: s.c, emb: Float32Array.from(s.e) }));
    } catch {
      this.shots = [];
    }
  }
}

export const displayName = (c: ClassInfo) => (c.model.toLowerCase().startsWith(c.brand.toLowerCase()) ? c.model : `${c.brand} ${c.model}`);

/** Probability of one gate option, e.g. gateP(r.gates, 'side', 'front'). */
export const gateP = (gates: GateResult[], gate: string, option: string) =>
  gates.find((g) => g.id === gate)?.options.find((o) => o.id === option)?.p ?? 0;
