import type { ModelConfig } from './model';

/**
 * What PhoneLens keeps on the device, and the user's permission for it.
 * The vision model lives in Cache Storage (MODEL_CACHE, written by the model
 * worker); runtimes and other build files in RUNTIME_CACHE (written by sw.js).
 */
export const MODEL_CACHE = 'phonelens-models-v1';
const CONSENT = 'phonelens.consent';
const BACKEND = 'phonelens.backend';

const ls = {
  get: (k: string) => {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set: (k: string, v: string) => {
    try {
      localStorage.setItem(k, v);
    } catch {
      /* private mode: fine, we'll just ask again */
    }
  },
  del: (k: string) => {
    try {
      localStorage.removeItem(k);
    } catch {
      /* ignore */
    }
  },
};

/** How many of the model's parts are already on this device. */
export async function storedParts(base: string, cfg: ModelConfig): Promise<number> {
  try {
    const cache = await caches.open(MODEL_CACHE);
    const hits = await Promise.all(cfg.parts.map((p) => cache.match(new URL(p, new URL(base, location.href)).href)));
    return hits.filter(Boolean).length;
  } catch {
    return 0;
  }
}

export const hasConsent = (modelId: string) => ls.get(`${CONSENT}:${modelId}`) === '1';
export const giveConsent = (modelId: string) => ls.set(`${CONSENT}:${modelId}`, '1');

/** Ask the browser not to evict our storage under pressure (may show a prompt in some browsers). */
export async function persist(): Promise<boolean | null> {
  try {
    if (!navigator.storage?.persist) return null;
    return (await navigator.storage.persisted()) || (await navigator.storage.persist());
  } catch {
    return null;
  }
}

export async function isPersisted(): Promise<boolean | null> {
  try {
    return navigator.storage?.persisted ? await navigator.storage.persisted() : null;
  } catch {
    return null;
  }
}

/** Bytes this site stores, and how much the browser allows. */
export async function usage(): Promise<{ usage: number; quota: number } | null> {
  try {
    const e = await navigator.storage?.estimate?.();
    return e ? { usage: e.usage ?? 0, quota: e.quota ?? 0 } : null;
  } catch {
    return null;
  }
}

/** Which backend was fastest last time (so we don't benchmark both again). */
export const rememberedBackend = (modelId: string) => {
  const v = ls.get(`${BACKEND}:${modelId}`);
  return v === 'webgpu' || v === 'wasm' ? v : null;
};
export const rememberBackend = (modelId: string, device: 'webgpu' | 'wasm') => ls.set(`${BACKEND}:${modelId}`, device);
export const forgetBackend = (modelId: string) => ls.del(`${BACKEND}:${modelId}`);

/** Delete everything PhoneLens stored (models, runtimes, permission). Trained phones are kept. */
export async function removeStored(modelId: string) {
  try {
    for (const name of await caches.keys()) if (name.startsWith('phonelens-')) await caches.delete(name);
  } catch {
    /* ignore */
  }
  ls.del(`${CONSENT}:${modelId}`);
  forgetBackend(modelId);
}

/**
 * On the first visit the page loads before the service worker controls it, so
 * those files aren't stored yet. Hand the worker the list so the app starts
 * offline next time.
 */
export async function storeLoadedFiles() {
  try {
    const reg = await navigator.serviceWorker?.ready;
    const urls = performance
      .getEntriesByType('resource')
      .map((e) => e.name)
      .concat(location.href.split('#')[0])
      .filter((u) => u.startsWith(location.origin));
    reg?.active?.postMessage({ type: 'store', urls: [...new Set(urls)] });
  } catch {
    /* no service worker: nothing to do */
  }
}
