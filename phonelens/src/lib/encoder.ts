import type { Introspection, ModelConfig } from './model';

export interface EncoderInfo {
  device: 'webgpu' | 'wasm';
  threads: number;
  ms: number;
}

export interface Encoded {
  embeds: Float32Array;
  intro: Introspection | null;
  ms: number;
}

interface Pending {
  resolve: (v: Encoded) => void;
  reject: (e: Error) => void;
}

/** Main-thread handle to the vision-transformer worker. */
export class Encoder {
  // created on first use: after the user agreed to the download, and once the
  // service worker controls the page (so the runtime it fetches is stored too)
  private _worker: Worker | null = null;
  private get worker() {
    return (this._worker ??= new Worker(new URL('./encoder.worker.ts', import.meta.url), { type: 'module' }));
  }
  private pending = new Map<number, Pending>();
  private nextId = 1;
  info: EncoderInfo | null = null;
  busy = false;
  /** `cached`: the bytes came from this device rather than the network. */
  onProgress: (loaded: number, total: number, stage: 'download' | 'compiling', cached: boolean) => void = () => {};

  get ready() {
    return this.info !== null;
  }

  init(base: string, config: ModelConfig, device: 'webgpu' | 'wasm' | null = null, threads: number | null = null): Promise<EncoderInfo> {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'progress') this.onProgress(m.loaded, m.total, m.stage ?? 'download', !!m.cached);
        else if (m.type === 'ready') {
          this.info = { device: m.device, threads: m.threads, ms: m.ms };
          resolve(this.info);
        } else if (m.type === 'encoded') {
          this.pending.get(m.id)?.resolve({ embeds: m.embeds, intro: m.intro, ms: m.ms });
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
      const ortBase = new URL(`${import.meta.env.BASE_URL}ort/${__ORT_VERSION__}/`, location.href).href;
      this.worker.postMessage({ type: 'init', base: new URL(base, location.href).href, ortBase, config, device, threads });
    });
  }

  /** `pixels` is a [batch, 3, size, size] normalised tensor. Ownership moves to the worker. */
  async encode(pixels: Float32Array, batch = 1, introspect = false): Promise<Encoded> {
    this.busy = true;
    try {
      const id = this.nextId++;
      return await new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        this.worker.postMessage({ type: 'encode', id, pixels, batch, introspect }, [pixels.buffer]);
      });
    } finally {
      this.busy = false;
    }
  }
}
