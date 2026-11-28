import type { ClassInfo, EmbeddingMeta, GateInfo, GateResult, Marginal, ScoreResult } from './types';

/** Weight of the newest frame in the running averages. */
const EMA = 0.35;
/**
 * Exponent on the "sum over its phones" maker route before multiplying with the
 * direct maker prompts. Makers with many catalogue entries collect probability
 * mass just by having more of them; 0.5 counters that (+1–2 points on the benchmark).
 */
const MODEL_ROUTE_WEIGHT = 0.5;

const softmax = (logits: ArrayLike<number>) => {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float32Array(logits.length);
  let z = 0;
  for (let i = 0; i < logits.length; i++) z += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= z;
  return out;
};

const sorted = (m: Map<string, number>): Marginal[] => [...m].map(([key, p]) => ({ key, p })).sort((a, b) => b.p - a.p);

/**
 * Zero-shot identification head.
 *
 * The image embedding is compared (cosine) with one text prototype per phone,
 * scaled by the model's learned logit scale and soft-maxed. The maker is
 * estimated two ways — by summing phone probabilities per brand, and with
 * direct brand prompts — and the two are multiplied. The same embedding also
 * answers small yes/no "gates" (is there a phone? which side is visible?).
 * Phones the user trains are handled by the Trainer, on top of this.
 */
export class Classifier {
  readonly classes: ClassInfo[];
  readonly gates: GateInfo[];
  readonly brandNames: string[];
  readonly dims: number;
  readonly logitScale: number;
  readonly modelId: string;
  private readonly W: Float32Array;
  private readonly brandRows: number[];
  private readonly brandOf: Int32Array;
  private smooth: Float32Array;
  private headSmooth: Float32Array;
  private gateSmooth: Float32Array[];
  /** Average image embedding of reference phone photos (for the trainer's synthetic negatives). */
  readonly imageMean: Float32Array | null;

  private constructor(meta: EmbeddingMeta, W: Float32Array) {
    this.classes = meta.classes;
    this.gates = meta.gates;
    this.brandNames = meta.brands.map((b) => b.name);
    this.brandRows = meta.brands.map((b) => b.row);
    this.dims = meta.dims;
    this.logitScale = meta.logitScale;
    this.modelId = meta.model;
    this.W = W;
    if (W.length !== meta.rows * this.dims) throw new Error('Embedding file does not match its metadata');
    this.brandOf = Int32Array.from(this.classes, (c) => this.brandNames.indexOf(c.brand));
    this.smooth = new Float32Array(this.classes.length);
    this.headSmooth = new Float32Array(this.brandNames.length);
    this.gateSmooth = this.gates.map((g) => new Float32Array(g.options.length));
    this.imageMean = meta.imageMean ? Float32Array.from(meta.imageMean) : null;
  }

  /** The (L2-normalised) text prototype of catalogue phone i. */
  textRow(i: number): Float32Array {
    return this.W.subarray(i * this.dims, (i + 1) * this.dims);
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

  /** Forget the running averages (e.g. when a different phone shows up). */
  reset() {
    this.smooth.fill(0);
    this.headSmooth.fill(0);
    this.gateSmooth.forEach((g) => g.fill(0));
  }

  private dot(row: number, e: ArrayLike<number>, offset = 0) {
    const { dims: D, W } = this;
    let s = 0;
    const o = row * D;
    for (let k = 0; k < D; k++) s += W[o + k] * e[offset + k];
    return s;
  }

  static normalize(raw: ArrayLike<number>, offset = 0, D = raw.length) {
    let n = 0;
    for (let k = 0; k < D; k++) n += raw[offset + k] ** 2;
    n = Math.sqrt(n) || 1;
    const out = new Float32Array(D);
    for (let k = 0; k < D; k++) out[k] = raw[offset + k] / n;
    return { v: out, norm: n };
  }

  /** Embedding → cosine similarities → logits (shared by live scoring and the evidence map). */
  private forward(raw: Float32Array) {
    const { v: embedding, norm: rawNorm } = Classifier.normalize(raw, 0, this.dims);
    const N = this.size;
    const sims = new Float32Array(N);
    for (let i = 0; i < N; i++) sims[i] = this.dot(i, embedding);
    const logits = new Float32Array(N);
    for (let i = 0; i < N; i++) logits[i] = this.logitScale * sims[i];
    const headLogits = this.brandRows.map((r) => this.logitScale * this.dot(r, embedding));
    return { embedding, rawNorm, sims, logits, headLogits };
  }

  /** Per-frame maker distribution (both routes combined), without touching running averages. */
  private frameBrands(probs: Float32Array, head: Float32Array) {
    const marg = new Float32Array(this.brandNames.length);
    probs.forEach((p, i) => (marg[this.brandOf[i]] += p));
    const comb = marg.map((m, b) => Math.pow(m, MODEL_ROUTE_WEIGHT) * head[b]);
    const z = comb.reduce((a, b) => a + b, 0) || 1;
    return { marg, comb: comb.map((c) => c / z) };
  }

  /** Log-probability of a phone for one embedding (used by the evidence map). */
  logProb(raw: Float32Array, cls: number): number {
    const f = this.forward(raw);
    const probs = softmax(f.logits);
    const { marg, comb } = this.frameBrands(probs, softmax(f.headLogits));
    const b = this.brandOf[cls];
    return Math.log(Math.max((comb[b] * probs[cls]) / (marg[b] || 1e-12), 1e-30));
  }

  /**
   * "Logit lens": push each layer's read-out through the same matching head
   * to see at which depth the answer appears.
   */
  lens(layerEmbeds: Float32Array, layers: number, cls: number, brand: string) {
    const D = this.dims;
    const b = this.brandNames.indexOf(brand);
    return Array.from({ length: layers }, (_, l) => {
      const { v } = Classifier.normalize(layerEmbeds, l * D, D);
      const probs = softmax(Array.from({ length: this.size }, (_, i) => this.logitScale * this.dot(i, v)));
      const head = softmax(this.brandRows.map((r) => this.logitScale * this.dot(r, v)));
      let top = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
      return { pClass: probs[cls], pBrand: head[b] ?? 0, top, cos: this.dot(cls, v) };
    });
  }

  score(raw: Float32Array): ScoreResult {
    const N = this.size;
    const { embedding, rawNorm, sims, logits, headLogits } = this.forward(raw);
    const probs = softmax(logits);
    const head = softmax(headLogits);

    const fresh = this.smooth.every((v) => v === 0);
    for (let i = 0; i < N; i++) this.smooth[i] = fresh ? probs[i] : (1 - EMA) * this.smooth[i] + EMA * probs[i];
    head.forEach((p, b) => (this.headSmooth[b] = fresh ? p : (1 - EMA) * this.headSmooth[b] + EMA * p));

    // Maker: route 1 (sum over its phones) × route 2 (brand prompts).
    const { marg, comb } = this.frameBrands(this.smooth, this.headSmooth);
    // Phones re-weighted so they agree with the combined maker estimate.
    const smooth = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const b = this.brandOf[i];
      smooth[i] = marg[b] > 0 ? (comb[b] * this.smooth[i]) / marg[b] : 0;
    }
    const order = [...smooth.keys()].sort((a, b) => smooth[b] - smooth[a]);
    const year = new Map<string, number>();
    this.classes.forEach((c, i) => c.year && year.set(String(c.year), (year.get(String(c.year)) ?? 0) + smooth[i]));
    const named = (arr: ArrayLike<number>) => sorted(new Map(this.brandNames.map((n, b) => [n, arr[b]])));

    const gates: GateResult[] = this.gates.map((g, gi) => {
      const gs = g.options.map((o) => this.dot(o.row, embedding));
      const p = softmax(gs.map((s) => this.logitScale * s));
      const acc = this.gateSmooth[gi];
      const first = acc.every((v) => v === 0);
      p.forEach((v, k) => (acc[k] = first ? v : (1 - EMA) * acc[k] + EMA * v));
      return { id: g.id, question: g.question, options: g.options.map((o, k) => ({ id: o.id, label: o.label, sim: gs[k], p: acc[k] })) };
    });

    return {
      raw,
      embedding,
      rawNorm,
      sims,
      logits,
      probs,
      smooth,
      order,
      brands: named(comb),
      brandsViaModels: named(marg),
      brandsViaHead: named(this.headSmooth),
      years: sorted(year),
      gates,
    };
  }
}

/** "Apple iPhone 14", "Xiaomi 14", "Grandma's vivo": the maker is prefixed unless the name already contains it. */
export const displayName = (c: Pick<ClassInfo, 'brand' | 'model'>) =>
  c.brand === 'Other' || c.model.toLowerCase().includes(c.brand.toLowerCase()) ? c.model : `${c.brand} ${c.model}`;

/** Probability of one gate option, e.g. gateP(r.gates, 'side', 'front'). */
export const gateP = (gates: GateResult[], gate: string, option: string) =>
  gates.find((g) => g.id === gate)?.options.find((o) => o.id === option)?.p ?? 0;
