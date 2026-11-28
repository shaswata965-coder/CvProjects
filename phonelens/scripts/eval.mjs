#!/usr/bin/env node
/**
 * Offline sanity check: classify still images with exactly the same maths the
 * browser uses (image tower → cosine vs text prototypes → softmax).
 *
 * Usage: node scripts/eval.mjs <image-or-dir> [...] [--dtype fp32|fp16|q8] [--top 5]
 * If a file name starts with a catalog id (e.g. "google-pixel-8-pro_1.jpg")
 * it is scored as top-1 / top-5 hit or miss.
 */
import { readFile, readdir, stat } from 'node:fs/promises';
import { join, basename, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AutoProcessor, CLIPVisionModelWithProjection, RawImage, env } from '@huggingface/transformers';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const flag = (n, d) => (args.includes(`--${n}`) ? args.splice(args.indexOf(`--${n}`), 2)[1] : d);
const dtype = flag('dtype', 'fp32');
const top = Number(flag('top', 5));
const MODEL_ID = flag('model', 'Xenova/mobileclip_s0');
if (process.env.HF_CACHE_DIR) env.cacheDir = process.env.HF_CACHE_DIR;

const tag = MODEL_ID.split('/').pop();
const meta = JSON.parse(await readFile(join(root, 'public/embeddings', `${tag}.json`), 'utf8'));
const buf = await readFile(join(root, 'public/embeddings', `${tag}.bin`));
const W = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const N = meta.classes.length, D = meta.dims;

const files = [];
for (const a of args) {
  if ((await stat(a)).isDirectory()) for (const f of (await readdir(a)).sort()) files.push(join(a, f));
  else files.push(a);
}

const processor = await AutoProcessor.from_pretrained(MODEL_ID);
const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, { dtype });

let hit1 = 0, hit5 = 0, brandHit = 0, scored = 0;
for (const f of files) {
  const image = await RawImage.read(f);
  const { image_embeds } = await model(await processor(image));
  const e = image_embeds.data;
  let n = 0;
  for (let k = 0; k < D; k++) n += e[k] * e[k];
  n = Math.sqrt(n);
  const sims = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let k = 0; k < D; k++) s += W[i * D + k] * e[k];
    sims[i] = s / n;
  }
  const max = Math.max(...sims);
  const ex = Array.from(sims, (s) => Math.exp(meta.logitScale * (s - max)));
  const Z = ex.reduce((a, b) => a + b, 0);
  const order = [...sims.keys()].sort((a, b) => sims[b] - sims[a]);
  const name = basename(f);
  const expected = meta.classes.find((c) => name.startsWith(c.id + '_'))?.id;
  const rank = expected ? order.findIndex((i) => meta.classes[i].id === expected) : -1;
  const brandP = {};
  meta.classes.forEach((c, i) => (brandP[c.brand] = (brandP[c.brand] ?? 0) + ex[i] / Z));
  const topBrand = Object.entries(brandP).sort((a, b) => b[1] - a[1])[0];
  if (expected) {
    scored++;
    if (rank === 0) hit1++;
    if (rank >= 0 && rank < 5) hit5++;
    if (topBrand[0] === meta.classes.find((c) => c.id === expected).brand) brandHit++;
  }
  console.log(`\n${name}${expected ? `  [expected ${expected}: rank ${rank + 1}]` : ''}  maker: ${topBrand[0]} ${(100 * topBrand[1]).toFixed(0)}%`);
  for (const i of order.slice(0, top)) {
    const c = meta.classes[i];
    console.log(`  ${(100 * ex[i] / Z).toFixed(1).padStart(5)}%  cos ${sims[i].toFixed(4)}  ${c.brand} ${c.model} (${c.year})`);
  }
}
if (scored) console.log(`\nModel top-1 ${hit1}/${scored}   top-5 ${hit5}/${scored}   maker ${brandHit}/${scored}`);
