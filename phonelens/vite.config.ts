import { createReadStream, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import basicSsl from '@vitejs/plugin-basic-ssl';

const ORT_DIST = fileURLToPath(new URL('./node_modules/onnxruntime-web/dist/', import.meta.url));
// The runtime lives under ort/<version>/, so the service worker can keep it forever.
const ORT_VERSION: string = JSON.parse(readFileSync(new URL('./node_modules/onnxruntime-web/package.json', import.meta.url), 'utf8')).version;
const ORT_FILES = ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'];

/**
 * Serves ONNX Runtime's WASM runtime unbundled under ort/. Multi-threaded WASM
 * spawns workers from the runtime's own script URL, which breaks when the
 * runtime is inlined into our worker bundle.
 */
function ortRuntime(): Plugin {
  return {
    name: 'ort-runtime',
    configureServer(server) {
      server.middlewares.use(`/ort/${ORT_VERSION}/`, (req, res, next) => {
        const file = (req.url ?? '').split('?')[0].replace(/^\//, '');
        if (!ORT_FILES.includes(file)) return next();
        res.setHeader('Content-Type', file.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
        createReadStream(ORT_DIST + file).pipe(res);
      });
    },
    generateBundle() {
      for (const file of ORT_FILES) this.emitFile({ type: 'asset', fileName: `ort/${ORT_VERSION}/${file}`, source: readFileSync(ORT_DIST + file) });
    },
  };
}

// `npm run dev:https` serves over HTTPS on your LAN so a phone can open the
// app — browsers only allow camera access from secure origins.
export default defineConfig(({ mode }) => ({
  base: './',
  plugins: [ortRuntime(), ...(mode === 'https' ? [basicSsl()] : [])],
  resolve: {
    // the build of ONNX Runtime that loads its WASM runtime from ort/ (see above)
    alias: { 'onnxruntime-web/webgpu': `${ORT_DIST}ort.webgpu.min.mjs` },
  },
  define: { __ORT_VERSION__: JSON.stringify(ORT_VERSION) },
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 1500 },
}));
