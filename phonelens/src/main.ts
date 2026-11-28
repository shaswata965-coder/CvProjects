import '@fontsource/plus-jakarta-sans/400.css';
import '@fontsource/plus-jakarta-sans/500.css';
import '@fontsource/plus-jakarta-sans/600.css';
import '@fontsource/plus-jakarta-sans/700.css';
import '@fontsource/plus-jakarta-sans/800.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/600.css';
import './styles.css';
import { Classifier, displayName } from './lib/classifier';
import { Detector } from './lib/detector';
import { Encoder } from './lib/encoder';
import { loadModelConfig } from './lib/model';
import { Preprocessor } from './lib/preprocess';
import {
  forgetBackend,
  giveConsent,
  hasConsent,
  isPersisted,
  persist,
  rememberBackend,
  rememberedBackend,
  removeStored,
  storedParts,
  storeLoadedFiles,
  usage,
} from './lib/storage';
import { Scanner, type ScoreEvent } from './lib/scanner';
import { FrameSource } from './lib/source';
import { Trainer } from './lib/trainer';
import type { ScanState } from './lib/types';
import { Insight } from './viz/insight';
import { Overlay } from './viz/overlay';
import { TrainingStudio } from './viz/training';

/** Exported by scripts/export_model.py + scripts/build_prototypes.py. */
const MODEL_ID = 'siglip2-b16-256';
const MODEL_BASE = `${import.meta.env.BASE_URL}models/${MODEL_ID}/`;
const EMBEDDINGS = `${import.meta.env.BASE_URL}embeddings/${MODEL_ID}`;

// Optional overrides for debugging: ?device=wasm|webgpu&detector=cpu|gpu
const params = new URLSearchParams(location.search);
const forceDevice = (['wasm', 'webgpu'] as const).find((d) => d === params.get('device')) ?? null;
const forceDelegate = params.get('detector') === 'cpu' ? 'CPU' : params.get('detector') === 'gpu' ? 'GPU' : null;
const forceThreads = Number(params.get('threads')) || null;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const card = $('camera-card');
const result = $('result');
const startError = $('start-error');

const source = new FrameSource($('video') as HTMLVideoElement, $('still') as HTMLImageElement);
const detector = new Detector();
const encoder = new Encoder();

const STATE_LABEL: Record<ScanState, string> = {
  idle: 'Waiting',
  searching: 'Searching',
  analysing: 'Analysing',
  screen: 'Turn it over',
  identified: 'Identified',
};

function hint(state: ScanState, mode: 'auto' | 'center') {
  switch (state) {
    case 'searching':
      return mode === 'auto' ? 'Looking for a phone — hold one up, back towards the camera' : 'Place the phone inside the square';
    case 'analysing':
      return 'Hold steady…';
    case 'screen':
      return 'That’s the screen side — flip the phone to show its back';
    default:
      return '';
  }
}

function showError(msg: string) {
  startError.textContent = msg;
  startError.hidden = false;
}

function setLoader(which: 'detector' | 'encoder', p: number | null, label?: string) {
  const el = $(`load-${which}`);
  el.dataset.done = p === 1 ? 'true' : 'false';
  el.style.setProperty('--p', String(p ?? 0));
  el.classList.toggle('indeterminate', p === null);
  el.querySelector('b')!.textContent = label ?? (p === null ? '…' : `${Math.round(p * 100)}%`);
}

function setPill(which: 'detector' | 'encoder', status: 'loading' | 'ready' | 'error', label?: string) {
  const el = $(`pill-${which}`);
  el.dataset.status = status;
  if (label) el.querySelector('span')!.textContent = label;
}

let toastTimer = 0;
function toast(msg: string) {
  let el = document.querySelector<HTMLDivElement>('.toast');
  if (!el) {
    el = document.createElement('div');
    el.className = 'toast';
    el.setAttribute('role', 'status');
    document.body.append(el);
  }
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el!.classList.remove('show'), 2600);
}

/** Runtimes + phone detector, compressed (the vision model's size comes from model.json). */
const EXTRAS_MB = 18;
const mb = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;

/** The permission dialog shown before anything heavy is downloaded. */
function askConsent(modelBytes: number): Promise<boolean> {
  const dialog = $('consent') as HTMLDialogElement;
  $('cs-model').textContent = mb(modelBytes);
  $('cs-total').textContent = `≈ ${Math.round(modelBytes / 1e6 + EXTRAS_MB)} MB`;
  void usage().then((u) => {
    $('cs-free').textContent = u && u.quota ? `This browser lets the site store up to ${(u.quota / 1e9).toFixed(1)} GB.` : '';
  });
  if (dialog.open) return new Promise((r) => dialog.addEventListener('close', () => r(dialog.returnValue === 'yes'), { once: true }));
  dialog.returnValue = '';
  dialog.showModal();
  return new Promise((r) => dialog.addEventListener('close', () => r(dialog.returnValue === 'yes'), { once: true }));
}

async function boot() {
  let classifier: Classifier;
  let cfg: Awaited<ReturnType<typeof loadModelConfig>>;
  try {
    [classifier, cfg] = await Promise.all([Classifier.load(EMBEDDINGS), loadModelConfig(MODEL_BASE)]);
  } catch (e) {
    showError(`Could not load the model description: ${(e as Error).message}`);
    return;
  }
  const label = cfg.label;
  $('load-encoder').querySelector('span')!.textContent = `Vision transformer · ${label} (${(cfg.bytes / 1e6).toFixed(0)} MB, open weights)`;
  setPill('encoder', 'loading', label);

  // ── models: downloaded once, with permission, then kept on this device ──
  const renderStorage = async () => {
    const n = await storedParts(MODEL_BASE, cfg);
    const note = $('storage-note');
    if (n === cfg.parts.length) {
      const [u, kept] = await Promise.all([usage(), isPersisted()]);
      note.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12l4 4 10-10" /></svg>
        Models stored on this device${u ? ` (${mb(u.usage)})` : ''}${kept ? ', protected from automatic clean-up' : ''}. Later visits don't download them again.
        <button type="button" class="linkish" id="btn-remove">Remove</button>`;
      $('btn-remove').onclick = async () => {
        if (!confirm('Remove the downloaded models from this device? They will be downloaded again next time, after asking you.')) return;
        await removeStored(MODEL_ID);
        location.reload();
      };
    } else {
      note.innerHTML = n
        ? `${n} of ${cfg.parts.length} model parts stored; the rest will download.`
        : `Nothing downloaded yet. The models (≈ ${Math.round(cfg.bytes / 1e6 + EXTRAS_MB)} MB) are fetched once, after you agree, then kept on this device.`;
    }
  };
  const alreadyStored = (await storedParts(MODEL_BASE, cfg)) === cfg.parts.length;
  let detectorReady: Promise<void> = Promise.resolve();
  let modelsStarted: Promise<void> | null = null;
  const loadModels = () =>
    (modelsStarted ??= (async () => {
      giveConsent(MODEL_ID);
      $('btn-download').hidden = true;
      void persist().then(() => renderStorage());
      setLoader('detector', null);
      setLoader('encoder', alreadyStored ? null : 0, alreadyStored ? 'on this device' : undefined);
      encoder.onProgress = (loaded, total, stage, cached) =>
        stage === 'compiling'
          ? setLoader('encoder', null, 'starting…')
          : cached
            ? setLoader('encoder', loaded / total, 'reading from this device')
            : setLoader('encoder', loaded / total, `${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`);
      detectorReady = detector
        .init(forceDelegate)
        .then(() => {
          setLoader('detector', 1, 'ready');
          setPill('detector', 'ready', `Detector · ${detector.delegate}`);
        })
        .catch((e) => {
          console.error(e);
          setLoader('detector', 0, 'failed');
          setPill('detector', 'error', 'Detector failed');
          showError(`The phone detector could not load (${e?.message ?? e}). You can still use “Centre” mode.`);
        });
      // reuse the backend that was fastest last time instead of benchmarking again
      const remembered = forceDevice ?? rememberedBackend(MODEL_ID);
      const encoderReady = encoder
        .init(MODEL_BASE, cfg, remembered, forceThreads)
        .catch((e) => {
          if (!remembered || forceDevice) throw e;
          forgetBackend(MODEL_ID);
          return encoder.init(MODEL_BASE, cfg, null, forceThreads);
        })
        .then((info) => {
          if (!forceDevice) rememberBackend(MODEL_ID, info.device);
          const where = info.device === 'webgpu' ? 'WebGPU' : `WASM ×${info.threads}`;
          setLoader('encoder', 1, `ready · ${where}`);
          setPill('encoder', 'ready', `${label} · ${where}`);
          insight.setEncoderInfo(info.device, info.threads);
        })
        .catch((e) => {
          console.error(e);
          setLoader('encoder', 0, 'failed');
          setPill('encoder', 'error', 'Model failed');
          showError(`The vision model could not load (${e?.message ?? e}).`);
        });
      await Promise.all([detectorReady, encoderReady]);
      void storeLoadedFiles();
      void renderStorage();
    })());
  /** Make sure the models are (being) loaded, asking first if they were never downloaded. */
  const ensureModels = async () => {
    if (modelsStarted) return true;
    if (alreadyStored || hasConsent(MODEL_ID) || (await askConsent(cfg.bytes))) {
      void loadModels();
      return true;
    }
    return false;
  };

  const pre = new Preprocessor(cfg);
  const trainer = new Trainer(classifier);
  const scanner = new Scanner(source, detector, encoder, classifier, pre, trainer);
  const insight = new Insight(scanner, source, classifier, cfg, trainer);
  const studio = new TrainingStudio(trainer, scanner, source, classifier, () => insight.updateTraining());
  const overlay = new Overlay($('overlay') as HTMLCanvasElement, source, scanner);

  void renderStorage();
  if (alreadyStored || hasConsent(MODEL_ID)) void loadModels();
  else {
    // first visit: nothing heavy is fetched until the user agrees
    setLoader('detector', 0, 'not downloaded');
    setLoader('encoder', 0, 'not downloaded');
    setPill('detector', 'loading', 'Detector · waiting');
    setPill('encoder', 'loading', `${label} · waiting`);
    $('btn-download').hidden = false;
    $('btn-download').onclick = () => void ensureModels();
    setTimeout(() => void ensureModels(), 500);
  }

  // ── result card ───────────────────────────────────────────────────────────
  const field = (id: string, value: string, p: number | null, sub: string) => {
    const el = $(id);
    el.querySelector('strong')!.textContent = value;
    (el.querySelector('.meter i') as HTMLElement).style.width = `${Math.round((p ?? 0) * 100)}%`;
    el.querySelector('em')!.textContent = sub;
  };
  const conf = (p: number) => `${Math.round(p * 100)}% ${p >= 0.6 ? 'sure' : p >= 0.3 ? 'likely' : 'best guess'}`;

  function renderResult(e: ScoreEvent | null) {
    const state = scanner.state;
    result.dataset.state = state;
    card.dataset.state = state;
    $('state-chip').textContent = STATE_LABEL[state];
    const h = hint(state, scanner.mode);
    $('cam-hint').textContent = h;
    $('cam-hint').classList.toggle('show', !!h && source.ready && !scanner.paused);

    const id = e?.id;
    if (!id || state === 'searching' || state === 'idle') {
      $('result-msg').textContent = source.ready ? hint(state, scanner.mode) || 'Looking…' : 'Start the camera to begin.';
      if (!id) {
        field('f-brand', '—', 0, '—');
        field('f-model', '—', 0, '—');
        field('f-year', '—', 0, '—');
        $('alts').innerHTML = '';
      }
    } else {
      field('f-brand', id.brand, id.pBrand, conf(id.pBrand));
      field('f-model', id.cls.model, id.pModel, conf(id.pModel) + (id.source === 'trained' ? ' · trained' : ''));
      field('f-year', id.year ?? '—', id.pYear, conf(id.pYear));
      $('result-msg').textContent =
        state === 'identified'
          ? id.source === 'trained'
            ? `Recognised by your trained classifier: ${displayName(id.cls)}.`
            : `Looks like the ${displayName(id.cls)}.`
          : state === 'screen'
            ? 'Screens all look alike — the back tells phones apart.'
            : 'Gathering evidence over a few frames…';
      $('alts').innerHTML = id.alternatives.length
        ? `<span>Also possible</span>${id.alternatives
            .map((a) => `<em>${a.cls.model}<small>${Math.round(a.p * 100)}%</small></em>`)
            .join('')}`
        : '';
    }
    result.dataset.source = id?.source ?? '';
  }
  scanner.events.on('score', (e) => renderResult(e));
  scanner.events.on('state', () => renderResult(scanner.lastScore));

  // ── controls ──────────────────────────────────────────────────────────────
  const begin = () => {
    insight.clear();
    card.dataset.source = source.kind;
    source.video.classList.toggle('mirrored', source.mirrored);
    $('start').classList.add('hidden');
    scanner.reset();
    renderResult(null);
  };

  $('btn-start').addEventListener('click', async () => {
    startError.hidden = true;
    if (!(await ensureModels())) {
      showError('PhoneLens needs its models on this device to recognise phones. Press “Download models” when you are ready.');
      return;
    }
    try {
      await source.startCamera('environment');
      begin();
      $('btn-flip').hidden = (await FrameSource.cameraCount()) < 2;
    } catch (e) {
      const err = e as DOMException;
      showError(
        err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow camera access in your browser settings, or use a photo instead.'
          : err.name === 'NotFoundError'
            ? 'No camera was found on this device. You can still try a photo or video.'
            : err.message,
      );
    }
  });

  const fileInput = $('file') as HTMLInputElement;
  const pickFile = async () => {
    if (await ensureModels()) fileInput.click();
    else showError('PhoneLens needs its models on this device to recognise phones. Press “Download models” when you are ready.');
  };
  $('btn-start-file').addEventListener('click', () => void pickFile());
  $('btn-file').addEventListener('click', () => void pickFile());
  fileInput.addEventListener('change', async () => {
    const f = fileInput.files?.[0];
    if (!f) return;
    try {
      await source.useFile(f);
      setPaused(false);
      begin();
      $('btn-flip').hidden = true;
    } catch (e) {
      showError(`Could not open that file: ${(e as Error).message}`);
    }
    fileInput.value = '';
  });

  $('btn-flip').addEventListener('click', async () => {
    try {
      await source.flip();
      source.video.classList.toggle('mirrored', source.mirrored);
      scanner.reset();
    } catch (e) {
      toast((e as Error).message);
    }
  });

  $('btn-mode').addEventListener('click', () => {
    scanner.mode = scanner.mode === 'auto' ? 'center' : 'auto';
    $('mode-label').textContent = scanner.mode === 'auto' ? 'Auto-detect' : 'Centre square';
    scanner.reset();
    toast(scanner.mode === 'auto' ? 'Auto-detect: the detector finds the phone for you' : 'Centre square: the model looks at the middle of the frame');
  });

  function setPaused(p: boolean) {
    scanner.paused = p;
    $('btn-pause').setAttribute('aria-pressed', String(p));
    card.classList.toggle('paused', p);
    $('live-dot').textContent = p ? 'frozen' : 'live';
    $('live-dot').classList.toggle('off', p);
    if (source.kind === 'camera' || source.kind === 'video') {
      if (p) source.video.pause();
      else source.video.play().catch(() => {});
    }
    renderResult(scanner.lastScore);
  }
  $('btn-pause').addEventListener('click', () => setPaused(!scanner.paused));
  document.addEventListener('keydown', (e) => {
    if (e.key === ' ' && source.ready && !(e.target instanceof HTMLInputElement) && !(e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      setPaused(!scanner.paused);
    }
  });

  // ── training ──────────────────────────────────────────────────────────────
  $('btn-teach').addEventListener('click', () => {
    const id = scanner.lastScore?.id;
    studio.open(id ? displayName(id.cls) : undefined);
  });

  // ── main loop ─────────────────────────────────────────────────────────────
  const loop = (now: number) => {
    scanner.tick(now);
    overlay.render(now);
    insight.render(now);
    studio.render(now);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  renderResult(null);
}

void boot();
