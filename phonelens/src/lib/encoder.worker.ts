/// <reference lib="webworker" />
/**
 * Runs the vision transformer off the main thread with ONNX Runtime Web.
 *
 * The ONNX graph was exported by scripts/export_model.py with extra outputs
 * besides the embedding (attention per layer, per read-out head, attention
 * rollout, a per-layer "logit lens" and token norms), so the UI can show what
 * happens inside the network on every frame.
 *
 * WebGPU when available and fast, otherwise multi-threaded WebAssembly
 * (threads need a cross-origin-isolated page; see public/coi.js).
 */
import * as ort from 'onnxruntime-web/webgpu';
import type { ModelConfig } from './model';

type Device = 'webgpu' | 'wasm';
let session: ort.InferenceSession | null = null;
let cfg: ModelConfig | null = null;

const CACHE = 'phonelens-models-v1';

/** Downloads the model parts (cached with the Cache API), reporting progress. */
async function fetchModel(base: string, c: ModelConfig): Promise<Uint8Array> {
  const cache = await caches.open(CACHE).catch(() => null);
  const out = new Uint8Array(c.bytes);
  let offset = 0;
  for (const part of c.parts) {
    const url = new URL(part, base).href;
    let res = (await cache?.match(url)) ?? null;
    const cached = !!res;
    if (!res) {
      res = await fetch(url);
      if (!res.ok) throw new Error(`Could not download ${part} (${res.status})`);
    }
    const reader = res.clone().body!.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > c.bytes) throw new Error('Model file is larger than expected');
      out.set(value, offset);
      offset += value.length;
      postMessage({ type: 'progress', loaded: offset, total: c.bytes, cached });
    }
    if (!cached && cache) await cache.put(url, res).catch(() => {});
  }
  if (offset !== c.bytes) throw new Error('Model download was incomplete');
  if (cache) void prune(cache, base, c);
  return out;
}

/** Remove parts of older model versions so updates don't pile up on the device. */
async function prune(cache: Cache, base: string, c: ModelConfig) {
  try {
    const keep = new Set(c.parts.map((p) => new URL(p, base).href));
    for (const req of await cache.keys()) if (/\/models\/[^/]+\/[^/]+\.part$/.test(new URL(req.url).pathname) && !keep.has(req.url)) await cache.delete(req);
  } catch {
    /* ignore */
  }
}

async function gpuOk() {
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    const adapter = gpu && (await gpu.requestAdapter());
    if (!adapter) return false;
    // A software rasteriser (e.g. SwiftShader) is much slower than WASM.
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo; isFallbackAdapter?: boolean }).info;
    const fallback = (adapter as { isFallbackAdapter?: boolean }).isFallbackAdapter || (info as { isFallbackAdapter?: boolean } | undefined)?.isFallbackAdapter;
    return !fallback && !/swiftshader/i.test(`${info?.vendor} ${info?.architecture} ${info?.description}`);
  } catch {
    return false;
  }
}

function create(bytes: Uint8Array, device: Device) {
  return ort.InferenceSession.create(bytes, { executionProviders: [device], graphOptimizationLevel: 'all' });
}

/** Warm-up (shader compilation, allocation), then time one pass. */
async function timeOne(s: ort.InferenceSession) {
  const size = cfg!.size;
  const x = new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size]);
  await s.run({ pixel_values: x });
  const t0 = performance.now();
  await s.run({ pixel_values: x });
  return performance.now() - t0;
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      cfg = msg.config as ModelConfig;
      ort.env.wasm.wasmPaths = msg.ortBase;
      ort.env.wasm.numThreads = msg.threads ?? (self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1);
      const bytes = await fetchModel(msg.base, cfg);
      postMessage({ type: 'progress', loaded: cfg.bytes, total: cfg.bytes, cached: true, stage: 'compiling' });
      const order: Device[] = msg.device ? [msg.device] : (await gpuOk()) ? ['webgpu', 'wasm'] : ['wasm'];
      const timings: Partial<Record<Device, number>> = {};
      let lastError: unknown;
      for (const device of order) {
        try {
          const s = await create(bytes, device);
          timings[device] = await timeOne(s);
          if (session) {
            // keep whichever backend is faster
            if (timings[device]! < timings.webgpu!) {
              await session.release();
              session = s;
            } else await s.release();
            break;
          }
          session = s;
          // A real GPU is fast; a software WebGPU adapter can be far slower than
          // WASM, so in that case also try WASM.
          if (device === 'webgpu' && timings.webgpu! <= 300) break;
        } catch (e) {
          lastError = e;
        }
      }
      if (!session) throw lastError ?? new Error('No ONNX Runtime backend available');
      const device: Device = timings.wasm !== undefined && (timings.webgpu === undefined || timings.wasm < timings.webgpu) ? 'wasm' : 'webgpu';
      postMessage({ type: 'ready', device, threads: device === 'wasm' ? ort.env.wasm.numThreads : 0, ms: performance.now() - t0 });
      return;
    }

    if (msg.type === 'encode') {
      const c = cfg!;
      const t0 = performance.now();
      const input = new ort.Tensor('float32', msg.pixels as Float32Array, [msg.batch, 3, c.size, c.size]);
      const r = await session!.run({ pixel_values: input });
      const ms = performance.now() - t0;
      const f = (k: string, n: number) => new Float32Array((r[k].data as Float32Array).subarray(0, n));
      const embeds = new Float32Array(r.image_embeds.data as Float32Array);
      // Internals are only needed for the first image of a batch (the live view).
      const P = c.grid * c.grid, L = c.layers, H = c.heads, D = c.dim;
      const intro = msg.introspect
        ? {
            layerAttn: f('layer_attn', L * P),
            headAttn: f('head_attn', H * P),
            rollout: f('rollout', P),
            layerEmbeds: f('layer_embeds', L * D),
            tokenNorms: f('token_norms', L * P),
          }
        : null;
      Object.values(r).forEach((t) => t.dispose?.());
      const transfer: Transferable[] = [embeds.buffer];
      if (intro) Object.values(intro).forEach((a) => transfer.push(a.buffer));
      postMessage({ type: 'encoded', id: msg.id, embeds, intro, ms }, transfer);
    }
  } catch (e) {
    postMessage({ type: 'error', id: msg.id, message: e instanceof Error ? e.message : String(e) });
  }
};
