/** Describes an exported vision model (public/models/<id>/model.json). */
export interface ModelConfig {
  id: string;
  /** Checkpoint name, e.g. "siglip-base-patch16-224". */
  name: string;
  /** Short display name, e.g. "SigLIP B/16". */
  label: string;
  source: string;
  license: string;
  kind: 'siglip' | 'clip';
  /** Input resolution (square). */
  size: number;
  patch: number;
  /** Patches per side (size / patch). */
  grid: number;
  layers: number;
  heads: number;
  /** Embedding size. */
  dim: number;
  mean: [number, number, number];
  std: [number, number, number];
  /** Weight format, e.g. "int8 weight-only (MatMulNBits)". */
  weights: string;
  /** Total size and the part files the model is split into (for static hosting). */
  bytes: number;
  parts: string[];
}

/** Internal values the exported graph returns alongside the embedding. */
export interface Introspection {
  /** [layers × patches] attention each patch gets from the read-out query, per layer. */
  layerAttn: Float32Array;
  /** [heads × patches] attention of each read-out head. */
  headAttn: Float32Array;
  /** [patches] attention rollout through all layers. */
  rollout: Float32Array;
  /** [layers × dim] each layer's state through the final norm + read-out ("logit lens"). */
  layerEmbeds: Float32Array;
  /** [layers × patches] L2 norm of every patch token after every layer. */
  tokenNorms: Float32Array;
}

export async function loadModelConfig(base: string): Promise<ModelConfig> {
  const r = await fetch(`${base}model.json`);
  if (!r.ok) throw new Error(`Could not load ${base}model.json`);
  return r.json();
}
