/// <reference lib="webworker" />
/**
 * Runs MobileCLIP's image tower off the main thread.
 * WebGPU when available, otherwise WebAssembly. The fp16 weights (23 MB)
 * produce the same embeddings as fp32; the int8 export does not, so we
 * never use it.
 */
import { CLIPVisionModelWithProjection, Tensor, env } from '@huggingface/transformers';

env.allowLocalModels = false;

const INPUT_SIZE = 256;

type Device = 'webgpu' | 'wasm';
type Dtype = 'fp16' | 'fp32';

let model: Awaited<ReturnType<typeof CLIPVisionModelWithProjection.from_pretrained>> | null = null;

async function gpuInfo(): Promise<{ ok: boolean; f16: boolean }> {
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return { ok: false, f16: false };
    const adapter = await gpu.requestAdapter();
    return { ok: !!adapter, f16: !!adapter?.features.has('shader-f16') };
  } catch {
    return { ok: false, f16: false };
  }
}

async function load(id: string, device: Device, dtype: Dtype) {
  return CLIPVisionModelWithProjection.from_pretrained(id, {
    device,
    dtype,
    progress_callback: (p: { status: string; file?: string; loaded?: number; total?: number }) => {
      if (p.status === 'progress' && p.file?.endsWith('.onnx')) {
        postMessage({ type: 'progress', file: p.file, loaded: p.loaded ?? 0, total: p.total ?? 0 });
      }
    },
  });
}

async function run(pixels: Float32Array, batch: number) {
  const input = new Tensor('float32', pixels, [batch, 3, INPUT_SIZE, INPUT_SIZE]);
  const out = await model!({ pixel_values: input });
  const embeds = out.image_embeds as Tensor;
  return new Float32Array(embeds.data as Float32Array);
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      const gpu = msg.device === 'wasm' ? { ok: false, f16: false } : await gpuInfo();
      const attempts: [Device, Dtype][] = gpu.ok ? [['webgpu', gpu.f16 ? 'fp16' : 'fp32'], ['wasm', 'fp16']] : [['wasm', 'fp16']];
      const blank = () => new Float32Array(3 * INPUT_SIZE * INPUT_SIZE).fill(0.5);
      let lastError: unknown;
      let gpuMs = Infinity;
      for (const [device, dtype] of attempts) {
        try {
          model = await load(msg.model, device, dtype);
          await run(blank(), 1); // warm-up: shader compilation / allocation
          const t1 = performance.now();
          await run(blank(), 1);
          const ms = performance.now() - t1;
          // A software WebGPU adapter can be far slower than WASM; if the GPU
          // run was slow, try WASM and keep whichever is faster.
          if (device === 'webgpu' && ms > 250 && msg.device !== 'webgpu') {
            gpuMs = ms;
            continue;
          }
          if (device === 'wasm' && ms > gpuMs) {
            model = await load(msg.model, 'webgpu', attempts[0][1]);
            postMessage({ type: 'ready', device: 'webgpu', dtype: attempts[0][1], ms: performance.now() - t0 });
            return;
          }
          postMessage({ type: 'ready', device, dtype, ms: performance.now() - t0 });
          return;
        } catch (e) {
          lastError = e;
          model = null;
        }
      }
      throw lastError;
    }
    if (msg.type === 'encode') {
      const t0 = performance.now();
      const embeds = await run(msg.pixels, msg.batch);
      const ms = performance.now() - t0;
      postMessage({ type: 'encoded', id: msg.id, embeds, ms }, [embeds.buffer]);
    }
  } catch (e) {
    postMessage({ type: 'error', id: msg.id, message: e instanceof Error ? e.message : String(e) });
  }
};
