/*
 * PhoneLens service worker.
 *
 * 1. Keeps the heavy files on the device once downloaded: the phone detector,
 *    the WebAssembly runtimes and other content-hashed build files are served
 *    cache-first, so later visits make no network requests for them. (The
 *    vision model itself is stored by the app in the same Cache Storage.)
 * 2. Everything else (the page, catalogue, model description) is fetched
 *    network-first and falls back to the stored copy, so the app also works
 *    offline after the first visit.
 * 3. Adds the cross-origin-isolation headers that unlock multi-threaded
 *    WebAssembly on hosts that can't set them (e.g. GitHub Pages).
 */
const RUNTIME = 'phonelens-runtime-v1';
const MODELS = 'phonelens-models-v1';

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) =>
  e.waitUntil(
    (async () => {
      for (const name of await caches.keys()) if (name.startsWith('phonelens-') && name !== RUNTIME && name !== MODELS) await caches.delete(name);
      await self.clients.claim();
    })(),
  ),
);

const isolate = (res) => {
  if (!res || res.status === 0 || res.type === 'opaque') return res;
  const headers = new Headers(res.headers);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
};

// Immutable files: versioned folders or content-hashed names. Model parts are
// stored by the app itself (with download progress), so they are left alone.
const IMMUTABLE = [/\/ort\/[^/]+\/[^/]+$/, /\/models\/detector\/[^/]+\.tflite$/, /\/assets\/[^/]+-[A-Za-z0-9_-]{8}\.(?:wasm|js|css|woff2?)$/];
const isModelPart = (p) => /\/models\/[^/]+\/[^/]+\.part$/.test(p);

/** Drop older builds of the same hashed asset ("index-OLDHASH.js" when "index-NEWHASH.js" arrives). */
async function prune(cache, url) {
  const m = url.pathname.match(/\/assets\/(.+)-[A-Za-z0-9_-]{8}(\.\w+)$/);
  if (!m) return;
  for (const req of await cache.keys()) {
    const p = new URL(req.url).pathname;
    const o = p.match(/\/assets\/(.+)-[A-Za-z0-9_-]{8}(\.\w+)$/);
    if (o && o[1] === m[1] && o[2] === m[2] && p !== url.pathname) await cache.delete(req);
  }
}

async function cacheFirst(e, url) {
  const cache = await caches.open(RUNTIME);
  const hit = await cache.match(e.request, { ignoreSearch: true });
  if (hit) return isolate(hit);
  const res = await fetch(e.request);
  if (res.ok) e.waitUntil(cache.put(e.request, res.clone()).then(() => prune(cache, url)).catch(() => {}));
  return isolate(res);
}

async function networkFirst(e) {
  const cache = await caches.open(RUNTIME);
  try {
    const res = await fetch(e.request);
    if (res.ok && res.type === 'basic') e.waitUntil(cache.put(e.request, res.clone()).catch(() => {}));
    return isolate(res);
  } catch (err) {
    const hit = await cache.match(e.request, { ignoreSearch: e.request.mode === 'navigate' });
    if (hit) return isolate(hit);
    throw err;
  }
}

self.addEventListener('fetch', (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin || req.headers.has('range')) return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (isModelPart(url.pathname)) return; // the app's model loader handles these
  if (url.pathname.includes('/api/')) return; // live answers (relay credentials): never stored
  e.respondWith(IMMUTABLE.some((r) => r.test(url.pathname)) ? cacheFirst(e, url) : networkFirst(e));
});

// The page sends the files it loaded before this worker took control (first
// visit), so they are on the device too and the app starts offline next time.
self.addEventListener('message', (e) => {
  if (e.data?.type !== 'store' || !Array.isArray(e.data.urls)) return;
  e.waitUntil(
    (async () => {
      const cache = await caches.open(RUNTIME);
      for (const u of e.data.urls) {
        const url = new URL(u, self.location.href);
        if (url.origin !== self.location.origin || isModelPart(url.pathname) || (await cache.match(url.href, { ignoreSearch: true }))) continue;
        try {
          const res = await fetch(url.href);
          if (res.ok) await cache.put(url.href, res);
        } catch {
          /* offline or gone: skip */
        }
      }
    })(),
  );
});
