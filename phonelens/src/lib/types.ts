/** Axis-aligned box in *normalised* source coordinates (0‥1). */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Detection {
  label: string;
  score: number;
  box: Box;
}

export interface ClassInfo {
  id: string;
  brand: string;
  model: string;
  year: number | null;
  look: string | null;
  /** t-SNE layout of the text prototype, 0‥1. */
  xy: [number, number];
}

/** A small yes/no zero-shot check (e.g. "which side faces the camera?"). */
export interface GateInfo {
  id: string;
  question: string;
  options: { id: string; label: string; row: number }[];
}

export interface GateResult {
  id: string;
  question: string;
  options: { id: string; label: string; sim: number; p: number }[];
}

export interface EmbeddingMeta {
  model: string;
  dims: number;
  logitScale: number;
  logitBias: number;
  generated: string;
  templates: string[];
  rows: number;
  classes: ClassInfo[];
  gates: GateInfo[];
  /** Direct maker head: one prototype per brand ("a phone with OPPO printed on the back", …). */
  brands: { name: string; row: number }[];
}

export interface Marginal {
  key: string;
  p: number;
}

/** Everything one pass through the identification head produced. */
export interface ScoreResult {
  /** Raw image embedding as returned by the image tower (before L2 norm). */
  raw: Float32Array;
  /** L2-normalised embedding. */
  embedding: Float32Array;
  rawNorm: number;
  /** Cosine similarity with every phone prototype. */
  sims: Float32Array;
  /** Extra logits contributed by taught examples (zeros when none). */
  memory: Float32Array;
  logits: Float32Array;
  /** Softmax of this frame alone (text prototypes + taught examples). */
  probs: Float32Array;
  /** Final phone probabilities: running average, re-weighted by the combined maker estimate. */
  smooth: Float32Array;
  /** Class indices sorted by `smooth`. */
  order: number[];
  /** Maker, combined from both routes. */
  brands: Marginal[];
  /** Maker route 1: summing the (averaged) phone probabilities per brand. */
  brandsViaModels: Marginal[];
  /** Maker route 2: the direct brand prompts. */
  brandsViaHead: Marginal[];
  years: Marginal[];
  /** Smoothed zero-shot checks: presence (phone / none) and side (back / screen). */
  gates: GateResult[];
}

export type ScanState = 'idle' | 'searching' | 'analysing' | 'screen' | 'identified';
