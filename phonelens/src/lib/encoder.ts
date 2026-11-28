export interface EncoderInfo {
  device: 'webgpu' | 'wasm';
  dtype: 'fp16' | 'fp32';
  ms: number;
}

interface Pending {
  resolve: (v: { embeds: Float32Array; ms: number }) => void;
  reject: (e: Error) => void;
}

/** Main-thread handle to the image-tower worker. */
export class Encoder {
  private worker = new Worker(new URL('./encoder.worker.ts', import.meta.url), { type: 'module' });
  private pending = new Map<number, Pending>();
  private nextId = 1;
  info: EncoderInfo | null = null;
  busy = false;
  onProgress: (loaded: number, total: number) => void = () => {};

  get ready() {
    return this.info !== null;
  }

  init(modelId: string, device: 'webgpu' | 'wasm' | null = null): Promise<EncoderInfo> {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'progress') this.onProgress(m.loaded, m.total);
        else if (m.type === 'ready') {
          this.info = { device: m.device, dtype: m.dtype, ms: m.ms };
          resolve(this.info);
        } else if (m.type === 'encoded') {
          this.pending.get(m.id)?.resolve({ embeds: m.embeds, ms: m.ms });
          this.pending.delete(m.id);
        } else if (m.type === 'error') {
          const p = m.id ? this.pending.get(m.id) : null;
          if (p) {
            p.reject(new Error(m.message));
            this.pending.delete(m.id);
          } else reject(new Error(m.message));
        }
      };
      this.worker.onerror = (e) => reject(new Error(e.message || 'Encoder worker failed to start'));
      this.worker.postMessage({ type: 'init', model: modelId, device });
    });
  }

  /** `pixels` is a [batch, 3, 256, 256] float tensor in 0‥1. Ownership moves to the worker. */
  async encode(pixels: Float32Array, batch = 1): Promise<{ embeds: Float32Array; ms: number }> {
    this.busy = true;
    try {
      const id = this.nextId++;
      return await new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        this.worker.postMessage({ type: 'encode', id, pixels, batch }, [pixels.buffer]);
      });
    } finally {
      this.busy = false;
    }
  }
}
