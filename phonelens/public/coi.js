/*
 * Cross-origin isolation for static hosts that can't set response headers
 * (e.g. GitHub Pages). As a page script it registers itself as a service
 * worker; as the worker it re-serves every same-origin response with
 *   Cross-Origin-Opener-Policy: same-origin
 *   Cross-Origin-Embedder-Policy: require-corp
 * which unlocks SharedArrayBuffer, so ONNX Runtime can run WASM on several
 * threads. Hosts that send these headers themselves (see vercel.json) skip it.
 */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (e) => {
    const req = e.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    if (new URL(req.url).origin !== self.location.origin) return;
    e.respondWith(
      fetch(req).then((res) => {
        if (!res || res.status === 0 || res.type === 'opaque') return res;
        const headers = new Headers(res.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
      }),
    );
  });
} else if (!window.crossOriginIsolated && window.isSecureContext && 'serviceWorker' in navigator) {
  const KEY = 'phonelens-coi-reload';
  navigator.serviceWorker
    .register(document.currentScript.src)
    .then((reg) => {
      const reloadOnce = () => {
        if (sessionStorage.getItem(KEY)) return; // the browser can't isolate this page: carry on single-threaded
        sessionStorage.setItem(KEY, '1');
        location.reload();
      };
      if (navigator.serviceWorker.controller) reloadOnce();
      else navigator.serviceWorker.addEventListener('controllerchange', reloadOnce);
    })
    .catch((err) => console.warn('Cross-origin isolation unavailable:', err));
}
