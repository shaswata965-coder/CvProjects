import { Classifier } from '../lib/classifier';
import { loadModelConfig } from '../lib/model';
import { ResultCard } from '../ui/result';
import { Insight } from '../viz/insight';
import { Overlay } from '../viz/overlay';
import { formatCode } from './protocol';
import { ShareViewer } from './viewer';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function setPill(id: string, status: 'loading' | 'ready' | 'error', label: string) {
  const el = $(id);
  el.dataset.status = status;
  el.querySelector('span')!.textContent = label;
}

/**
 * This screen watches a phone that shares its scan (opened as ?watch=CODE).
 * Nothing heavy is downloaded: the phone runs the models; this screen shows
 * its camera and replays its results through the same views.
 */
export async function bootWatch(code: string | null, modelBase: string, embeddings: string) {
  document.body.classList.add('watching');
  const card = $('camera-card');
  const wait = $('watch-wait');
  $('start').classList.add('hidden');
  wait.classList.remove('hidden');
  card.dataset.source = 'none';

  const showWait = (title: string, msg: string, error: string | null, ended = false) => {
    $('ww-title').textContent = title;
    $('ww-msg').textContent = msg;
    $('ww-error').textContent = error ?? '';
    $('ww-error').hidden = !error;
    $('ww-actions').hidden = !ended;
  };
  $('ww-retry').addEventListener('click', () => location.reload());
  const leave = $('btn-share');
  leave.dataset.state = 'leave';
  $('share-label').textContent = 'Stop watching';
  leave.title = 'Stop watching and use PhoneLens on this device';
  leave.addEventListener('click', () => (location.href = './'));

  if (!code) {
    showWait('That link has no valid code', 'A sharing code has 6 letters and digits, like K7M-4QX. Open the link the phone shows, or enter its code.', null, true);
    return;
  }
  document.title = `Watching ${formatCode(code)} · PhoneLens`;
  const priv = $('pill-private');
  priv.classList.remove('pill-plain');
  priv.dataset.status = 'loading';
  priv.title = 'This screen shows what the phone is scanning. The phone runs the models.';
  priv.innerHTML = `<i></i><span>Watching ${formatCode(code)}</span>`;
  setPill('pill-detector', 'loading', 'Phone’s detector');
  setPill('pill-encoder', 'loading', 'Phone’s model');
  showWait('Connecting to the phone…', `Code ${formatCode(code)}`, null);

  let classifier: Classifier;
  let cfg: Awaited<ReturnType<typeof loadModelConfig>>;
  try {
    [classifier, cfg] = await Promise.all([Classifier.load(embeddings), loadModelConfig(modelBase)]);
  } catch (e) {
    showWait('Could not start', 'The phone catalogue did not load.', (e as Error).message, true);
    return;
  }

  const video = $('video') as HTMLVideoElement;
  const viewer = new ShareViewer(code, video, cfg);
  const { scanner, source } = viewer;
  const insight = new Insight(scanner, source, classifier, cfg, viewer.trainer);
  const overlay = new Overlay($('overlay') as HTMLCanvasElement, source, scanner);
  const result = new ResultCard(scanner, source, 'Waiting for the phone…');
  scanner.events.on('score', (e) => result.render(e));
  scanner.events.on('state', () => result.render(scanner.lastScore));
  viewer.onTrained = () => insight.updateTraining();
  viewer.onNewSource = () => insight.clear();

  // ── controls: sent to the phone, which applies them and reports back ────────
  const control = (action: Parameters<ShareViewer['send']>[0]) => viewer.send(action);
  $('btn-mode').addEventListener('click', () => control('mode'));
  $('btn-pause').addEventListener('click', () => control(scanner.paused ? 'resume' : 'pause'));
  $('btn-flip').addEventListener('click', () => control('flip'));
  document.addEventListener('keydown', (e) => {
    if (e.key === ' ' && source.ready && !(e.target instanceof HTMLInputElement) && !(e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      control(scanner.paused ? 'resume' : 'pause');
    }
  });

  const render = () => {
    const st = viewer.status;
    const live = viewer.state === 'watching' && source.ready;
    card.dataset.source = viewer.state === 'watching' ? source.kind : 'none';
    video.classList.toggle('mirrored', source.mirrored);
    wait.classList.toggle('hidden', live);
    const c = formatCode(code);
    if (viewer.state === 'ended') showWait('Sharing ended', viewer.message, viewer.problem, true);
    else if (viewer.state === 'connecting') showWait('Connecting to the phone…', viewer.message || `Code ${c}`, viewer.problem);
    else if (viewer.state === 'waiting') showWait('Connected to the phone', 'Waiting for it to start its camera, or open a photo or video.', viewer.problem);
    else if (!live) showWait('Starting the video…', 'Connected to the phone.', viewer.problem);
    result.setIdleMessage(viewer.state === 'ended' ? 'Sharing ended.' : viewer.state === 'connecting' ? 'Connecting to the phone…' : 'Waiting for the phone’s camera…');

    priv.dataset.status = viewer.state === 'ended' ? 'error' : viewer.state === 'connecting' ? 'loading' : 'ready';
    priv.querySelector('span')!.textContent =
      viewer.state === 'ended' ? `Ended · ${c}` : viewer.state === 'connecting' ? `Watching ${c}` : `Watching ${c}${viewer.route === 'relayed' ? ' · via relay' : viewer.route === 'direct' ? ' · direct' : ''}`;
    priv.title =
      viewer.route === 'relayed'
        ? 'The networks block a direct connection, so a relay server forwards the encrypted stream.'
        : 'This screen shows what the phone is scanning. The phone runs the models.';
    if (!st) {
      $('live-dot').textContent = 'offline';
      $('live-dot').classList.add('off');
      return;
    }
    setPill('pill-detector', st.detector.status, st.detector.status === 'ready' ? `Phone’s detector · ${st.detector.delegate ?? ''}` : st.detector.status === 'error' ? 'Phone’s detector failed' : 'Phone’s detector · loading');
    const where = st.encoder.device === 'webgpu' ? 'WebGPU' : st.encoder.device === 'wasm' ? `WASM ×${st.encoder.threads}` : '';
    setPill('pill-encoder', st.encoder.status, st.encoder.status === 'ready' ? `${st.encoder.label} · ${where}, on the phone` : st.encoder.status === 'error' ? 'Phone’s model failed' : `${st.encoder.label} · loading on the phone`);
    if (st.encoder.device) insight.setEncoderInfo(st.encoder.device, st.encoder.threads);

    $('mode-label').textContent = st.mode === 'auto' ? 'Auto-detect' : 'Centre square';
    $('btn-flip').hidden = !(st.canFlip && st.source.kind === 'camera');
    $('btn-pause').setAttribute('aria-pressed', String(st.paused));
    card.classList.toggle('paused', st.paused && viewer.state === 'watching');
    $('live-dot').textContent = viewer.state !== 'watching' ? 'offline' : st.paused ? 'frozen' : 'live';
    $('live-dot').classList.toggle('off', st.paused || viewer.state !== 'watching');
    // a frozen phone: hold the picture here too (the camera keeps streaming underneath)
    if (st.paused && !video.paused) video.pause();
    else if (!st.paused && video.paused && video.srcObject) video.play().catch(() => {});
    result.render(scanner.lastScore);
  };
  viewer.onChange = render;
  for (const ev of ['loadeddata', 'resize', 'emptied'] as const) video.addEventListener(ev, render);
  window.addEventListener('pagehide', () => viewer.leave());

  const loop = (now: number) => {
    try {
      overlay.render(now);
      insight.render(now);
    } catch (e) {
      console.warn(e);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  render();
  await viewer.start();
}
