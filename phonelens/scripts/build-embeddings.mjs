#!/usr/bin/env node
/**
 * Builds the "text prototypes" the browser app compares camera crops against.
 *
 * For every phone in catalog/phones.json we write several natural-language
 * prompts (name, year, visual description of the back), push them through
 * MobileCLIP's *text* tower, L2-normalise, average (prompt ensembling) and
 * re-normalise. The browser then only needs the small *image* tower.
 *
 * We also lay the prototypes out in 2D with t-SNE so the UI can draw the
 * embedding space as a map.
 *
 * Usage: node scripts/build-embeddings.mjs [--model Xenova/mobileclip_s0]
 */
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AutoTokenizer, CLIPTextModelWithProjection, env } from '@huggingface/transformers';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const MODEL_ID = opt('model', 'Xenova/mobileclip_s0');
const OUT_DIR = join(root, 'public', 'embeddings');
if (process.env.HF_CACHE_DIR) env.cacheDir = process.env.HF_CACHE_DIR;

export const fullName = (p) =>
  p.model.toLowerCase().startsWith(p.brand.toLowerCase()) ? p.model : `${p.brand} ${p.model}`;

export function promptsFor(p) {
  const name = fullName(p);
  // Chosen with scripts/eval.mjs: name-based prompts carry what the model
  // learned from captions; the visual description helps for phones that are
  // newer than its training data.
  return [`a photo of the ${name}.`, `a photo of the back of the ${name}.`, `${name}: ${p.look}.`];
}

const slug = (s) => s.toLowerCase().replace(/\+/g, ' plus').replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');

function normalize(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}

/** Small exact t-SNE (N is ~150, so O(N^2) is fine). */
function tsne(vectors, { perplexity = 12, iters = 1500, seed = 7 } = {}) {
  const N = vectors.length;
  let s = seed;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const D = Array.from({ length: N }, () => new Float64Array(N));
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) {
      let dot = 0;
      for (let k = 0; k < vectors[i].length; k++) dot += vectors[i][k] * vectors[j][k];
      D[i][j] = D[j][i] = 2 - 2 * dot; // squared euclidean distance of unit vectors
    }
  // Binary search per point for the bandwidth that matches the perplexity.
  const P = Array.from({ length: N }, () => new Float64Array(N));
  const target = Math.log(perplexity);
  for (let i = 0; i < N; i++) {
    let lo = -Infinity, hi = Infinity, beta = 1;
    for (let t = 0; t < 60; t++) {
      let sum = 0, H = 0;
      for (let j = 0; j < N; j++) if (j !== i) { P[i][j] = Math.exp(-D[i][j] * beta); sum += P[i][j]; }
      for (let j = 0; j < N; j++) if (j !== i) { P[i][j] /= sum; if (P[i][j] > 1e-12) H -= P[i][j] * Math.log(P[i][j]); }
      if (Math.abs(H - target) < 1e-5) break;
      if (H > target) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2; }
    }
  }
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) P[i][j] = P[j][i] = Math.max((P[i][j] + P[j][i]) / (2 * N), 1e-12);

  const Y = Array.from({ length: N }, () => [rand() * 1e-2, rand() * 1e-2]);
  const vel = Array.from({ length: N }, () => [0, 0]);
  const Q = Array.from({ length: N }, () => new Float64Array(N));
  for (let it = 0; it < iters; it++) {
    const exag = it < 250 ? 12 : 1;
    const mom = it < 250 ? 0.5 : 0.8;
    let qsum = 0;
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) {
        const dx = Y[i][0] - Y[j][0], dy = Y[i][1] - Y[j][1];
        Q[i][j] = Q[j][i] = 1 / (1 + dx * dx + dy * dy);
        qsum += 2 * Q[i][j];
      }
    for (let i = 0; i < N; i++) {
      let gx = 0, gy = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const m = (exag * P[i][j] - Q[i][j] / qsum) * Q[i][j];
        gx += 4 * m * (Y[i][0] - Y[j][0]);
        gy += 4 * m * (Y[i][1] - Y[j][1]);
      }
      vel[i][0] = mom * vel[i][0] - 10 * gx;
      vel[i][1] = mom * vel[i][1] - 10 * gy;
    }
    for (let i = 0; i < N; i++) { Y[i][0] += vel[i][0]; Y[i][1] += vel[i][1]; }
  }
  // Robust normalisation (2nd–98th percentile) into [0.05, 0.95]…
  const norm = (vals) => {
    const sorted = [...vals].sort((a, b) => a - b);
    const lo = sorted[Math.floor(N * 0.02)], hi = sorted[Math.ceil(N * 0.98) - 1];
    return vals.map((v) => Math.min(0.95, Math.max(0.05, 0.05 + (0.9 * (v - lo)) / (hi - lo || 1))));
  };
  const xs = norm(Y.map((p) => p[0])), ys = norm(Y.map((p) => p[1]));
  // …then nudge apart points that would overlap on screen.
  const P2 = xs.map((x, i) => [x, ys[i]]);
  const minD = 0.04;
  for (let it = 0; it < 300; it++) {
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) {
        const dx = P2[j][0] - P2[i][0], dy = P2[j][1] - P2[i][1];
        const d = Math.hypot(dx, dy) || 1e-6;
        if (d >= minD) continue;
        const push = (minD - d) / 2;
        P2[i][0] -= (dx / d) * push; P2[i][1] -= (dy / d) * push;
        P2[j][0] += (dx / d) * push; P2[j][1] += (dy / d) * push;
      }
    for (const p of P2) { p[0] = Math.min(0.96, Math.max(0.04, p[0])); p[1] = Math.min(0.96, Math.max(0.04, p[1])); }
  }
  return P2;
}

async function main() {
  const catalog = JSON.parse(await readFile(join(root, 'catalog', 'phones.json'), 'utf8'));
  const phones = catalog.phones.map((p) => ({ id: slug(fullName(p)), ...p, prompts: promptsFor(p) }));
  const ids = new Set();
  for (const e of phones) {
    if (ids.has(e.id)) throw new Error(`duplicate id ${e.id}`);
    ids.add(e.id);
  }
  // Gate options are stored as extra rows after the phone prototypes.
  const gateRows = catalog.gates.flatMap((g) => g.options.map((o) => ({ gate: g.id, ...o })));

  console.log(`Loading ${MODEL_ID} text tower…`);
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
  const textModel = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, { dtype: 'fp32' });

  const encode = async (prompts) => {
    const inputs = tokenizer(prompts, { padding: 'max_length', truncation: true });
    const { text_embeds } = await textModel(inputs);
    const rows = text_embeds.tolist().map(normalize);
    return normalize(rows[0].map((_, k) => rows.reduce((a, r) => a + r[k], 0) / rows.length));
  };
  const all = [...phones, ...gateRows];
  const protos = [];
  for (const [i, e] of all.entries()) {
    protos.push(await encode(e.prompts));
    if (i % 20 === 0) process.stdout.write(`  ${i + 1}/${all.length}\r`);
  }
  const dims = protos[0].length;
  console.log(`\nEncoded ${phones.length} phones + ${gateRows.length} gate options → ${dims}-d prototypes`);

  const layout = tsne(protos.slice(0, phones.length));
  const flat = new Float32Array(all.length * dims);
  protos.forEach((v, i) => flat.set(v, i * dims));

  const tag = MODEL_ID.split('/').pop();
  await mkdir(OUT_DIR, { recursive: true });
  await writeFile(join(OUT_DIR, `${tag}.bin`), Buffer.from(flat.buffer));
  let row = phones.length;
  const meta = {
    model: MODEL_ID,
    dims,
    logitScale: 100,
    generated: new Date().toISOString().slice(0, 10),
    templates: promptsFor({ brand: '{brand}', model: '{model}', year: '{year}', look: '{look}' }),
    rows: all.length,
    classes: phones.map((e, i) => ({
      id: e.id,
      brand: e.brand,
      model: e.model,
      year: e.year,
      look: e.look,
      xy: layout[i].map((v) => +v.toFixed(4)),
    })),
    gates: catalog.gates.map((g) => ({
      id: g.id,
      question: g.question,
      options: g.options.map((o) => ({ id: o.id, label: o.label, row: row++ })),
    })),
  };
  await writeFile(join(OUT_DIR, `${tag}.json`), JSON.stringify(meta, null, 1));
  console.log(`Wrote public/embeddings/${tag}.bin and ${tag}.json`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
