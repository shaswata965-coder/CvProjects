/*
 * Registers the PhoneLens service worker (sw.js): it keeps the downloaded
 * models and runtimes on this device, lets the app start offline, and makes
 * the page cross-origin isolated (multi-threaded WebAssembly) on hosts that
 * can't send the headers themselves, like GitHub Pages. In that last case the
 * page reloads once, the first time, so the worker can add the headers.
 */
(function () {
  if (!window.isSecureContext || !('serviceWorker' in navigator)) return;
  var KEY = 'phonelens-coi-reload';
  var needsIsolation = !window.crossOriginIsolated;
  var base = document.currentScript.src.replace(/coi\.js(\?.*)?$/, '');
  navigator.serviceWorker
    .register(base + 'sw.js')
    .then(function () {
      if (!needsIsolation) return;
      var reloadOnce = function () {
        if (sessionStorage.getItem(KEY)) return; // this browser can't isolate the page: carry on single-threaded
        sessionStorage.setItem(KEY, '1');
        location.reload();
      };
      if (navigator.serviceWorker.controller) reloadOnce();
      else navigator.serviceWorker.addEventListener('controllerchange', reloadOnce);
    })
    .catch(function (err) {
      console.warn('Service worker unavailable:', err);
    });
})();
