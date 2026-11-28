import { displayName, type Classifier } from '../lib/classifier';
import type { Scanner, ScoreEvent } from '../lib/scanner';
import type { FrameSource } from '../lib/source';
import { GATE, NEGATIVE, STEPS, normalize, type TrainLabel, type Trainer, type TrainProgress } from '../lib/trainer';
import { C, diverging, drawCover, rrect, surface, text } from './canvas';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const PALETTE = ['#8b6cf6', '#34b37e', '#ef7f9b', '#e0a23b', '#4aa3df', '#b36cd9', '#2fb3b3', '#d9773f'];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
};
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

interface MapPoint {
  x: number;
  y: number;
  v: Float32Array;
  kind: 'pseudo' | 'neg' | 'pos';
  label: string;
}

/** Top-2 principal components by power iteration (small n, D = 768). */
function pca2(rows: Float32Array[]) {
  const n = rows.length, D = rows[0].length;
  const mu = new Float32Array(D);
  rows.forEach((r) => r.forEach((x, k) => (mu[k] += x / n)));
  const X = rows.map((r) => Float32Array.from(r, (x, k) => x - mu[k]));
  const comps: Float32Array[] = [];
  for (let c = 0; c < 2; c++) {
    let v = Float32Array.from({ length: D }, (_, k) => Math.sin(k * (c + 1.37)));
    for (let it = 0; it < 40; it++) {
      const next = new Float32Array(D);
      for (const x of X) {
        const s = dot(x, v);
        for (let k = 0; k < D; k++) next[k] += s * x[k];
      }
      for (const p of comps) {
        const s = dot(next, p);
        for (let k = 0; k < D; k++) next[k] -= s * p[k];
      }
      v = normalize(next);
    }
    comps.push(v);
  }
  return { mu, p1: comps[0], p2: comps[1] };
}

/** The "Train on live examples" section: capture, label, train, and see how it works. */
export class TrainingStudio {
  private visible = new Set<string>();
  private colors = new Map<string, string>();
  private progress: TrainProgress | null = null;
  private liveLoss: number[] = [];
  private focus: string | null = null;
  private map: { mu: Float32Array; p1: Float32Array; p2: Float32Array; pts: MapPoint[]; box: [number, number, number, number] } | null = null;
  private mapDirty = true;
  private score: ScoreEvent | null = null;
  private busy = false;
  private flashUntil = 0;
  private lastPreview = 0;
  private imgs = new Map<string, HTMLImageElement>();

  constructor(
    private trainer: Trainer,
    private scanner: Scanner,
    private source: FrameSource,
    private classifier: Classifier,
    private onTrained: () => void,
  ) {
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => (e.isIntersecting ? this.visible.add(e.target.id) : this.visible.delete(e.target.id))),
      { rootMargin: '60px' },
    );
    for (const id of ['tr-preview', 'tr-emb', 'tr-loss', 'tr-map']) io.observe($(id));

    // label input: catalogue phones as suggestions, anything else becomes a new phone
    $('tr-phones').innerHTML = classifier.classes.map((c) => `<option value="${esc(displayName(c))}">${c.year ?? ''}</option>`).join('');
    $('tr-brand').innerHTML = [...classifier.brandNames, 'Other'].map((b) => `<option>${esc(b)}</option>`).join('');
    $('tr-name').addEventListener('input', () => this.describeLabel());
    $('tr-brand').addEventListener('change', () => {
      ($('tr-brand') as HTMLSelectElement).dataset.touched = '1';
      this.describeLabel();
    });

    $('tr-shot').addEventListener('click', () => void this.captureMany(1));
    $('tr-burst').addEventListener('click', () => void this.captureMany(8));
    $('tr-neg').addEventListener('click', () => void this.captureMany(1, true));
    $('tr-recent').addEventListener('click', () => this.addRecent());
    $('tr-train').addEventListener('click', () => void this.train());
    $('tr-reset').addEventListener('click', () => {
      if (!this.trainer.shots.length || confirm('Delete all captured photos and trained phones on this device?')) {
        this.trainer.clear();
        this.scanner.refresh();
        this.onTrained();
      }
    });
    $('tr-gallery').addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-shot]');
      if (btn) this.trainer.removeShot(btn.dataset.shot!);
    });
    $('tr-focus').addEventListener('change', () => (this.focus = ($('tr-focus') as HTMLSelectElement).value || null));

    this.trainer.onChange = () => {
      this.mapDirty = true;
      this.renderGallery();
      this.renderMetrics();
    };
    scanner.events.on('score', (e) => {
      this.score = e;
      this.renderDecision();
    });
    this.renderGallery();
    this.renderMetrics();
    this.describeLabel();
  }

  /** Jump here from "Wrong? Train it". */
  open(currentGuess?: string) {
    $('train').scrollIntoView({ behavior: 'smooth', block: 'start' });
    const input = $('tr-name') as HTMLInputElement;
    if (currentGuess) input.placeholder = `Recognised as “${currentGuess}”. What is it really?`;
    setTimeout(() => input.focus({ preventScroll: true }), 400);
  }

  private color(label: string) {
    if (label === NEGATIVE) return '#5b5478';
    if (!this.colors.has(label)) this.colors.set(label, PALETTE[this.colors.size % PALETTE.length]);
    return this.colors.get(label)!;
  }

  private currentLabel(): TrainLabel | null {
    const name = ($('tr-name') as HTMLInputElement).value;
    const year = Number(($('tr-year') as HTMLInputElement).value) || null;
    return this.trainer.resolveLabel(name, ($('tr-brand') as HTMLSelectElement).value, year);
  }

  private describeLabel() {
    const name = ($('tr-name') as HTMLInputElement).value.trim();
    const sel = $('tr-brand') as HTMLSelectElement;
    const l = name ? this.trainer.resolveLabel(name, sel.value) : null;
    $('tr-new').hidden = !l?.custom;
    if (l?.custom && sel.dataset.touched !== '1') {
      // guess the maker from any word of the name ("Grandma's vivo" → vivo)
      const words = name.toLowerCase().split(/[^a-z0-9]+/);
      const guess = this.classifier.brandNames.find((b) => words.includes(b.toLowerCase()));
      if (guess) sel.value = guess;
    }
    $('tr-match').innerHTML = !l
      ? 'Type a phone from the catalogue, or any new name.'
      : l.custom
        ? `<b>New phone</b> (not in the catalogue): pick its maker; the year is optional.`
        : `Catalogue phone: <b>${esc(displayName(l))}</b>${l.year ? ` · ${l.year}` : ''}`;
  }

  private thumb(image: ImageData) {
    const src = document.createElement('canvas');
    src.width = image.width;
    src.height = image.height;
    src.getContext('2d')!.putImageData(image, 0, 0);
    const c = document.createElement('canvas');
    c.width = c.height = 96;
    c.getContext('2d')!.drawImage(src, 0, 0, 96, 96);
    return c.toDataURL('image/jpeg', 0.75);
  }

  private setBusy(b: boolean, msg?: string) {
    this.busy = b;
    for (const id of ['tr-shot', 'tr-burst', 'tr-neg', 'tr-recent', 'tr-train', 'tr-reset']) ($(id) as HTMLButtonElement).disabled = b;
    if (msg !== undefined) $('tr-hint').textContent = msg;
  }

  private needSource() {
    if (this.source.ready) return false;
    $('tr-hint').textContent = 'Start the camera (or open a photo) first: captures come from the live view.';
    return true;
  }

  private async captureMany(n: number, negative = false) {
    if (this.busy || this.needSource()) return;
    const label = negative ? NEGATIVE : this.currentLabel();
    if (!label) {
      ($('tr-name') as HTMLInputElement).focus();
      $('tr-match').innerHTML = '<b class="warn">Name the phone first</b>, then capture it.';
      return;
    }
    this.setBusy(true);
    try {
      for (let i = 0; i < n; i++) {
        if (n > 1) $('tr-hint').textContent = `Capturing ${i + 1}/${n}: tilt or turn the phone a little between shots…`;
        const c = await this.scanner.capture();
        this.flashUntil = performance.now() + 220;
        this.trainer.addShot(label, c.emb, c.flip, this.thumb(c.image));
        if (n > 1) await sleep(350);
      }
      $('tr-hint').textContent = negative
        ? 'Counter-example added: the classifiers will learn this is not one of your phones.'
        : this.trainer.shotsOf((label as TrainLabel).id).length < 5
          ? 'Good. A few more from other angles (aim for 6–10), then Train.'
          : 'Enough to train: press Train (you can keep adding shots later).';
    } catch (e) {
      $('tr-hint').textContent = `Capture failed: ${(e as Error).message}`;
    } finally {
      this.setBusy(false);
    }
  }

  private addRecent() {
    if (this.needSource()) return;
    const label = this.currentLabel();
    if (!label) {
      ($('tr-name') as HTMLInputElement).focus();
      $('tr-match').innerHTML = '<b class="warn">Name the phone first</b>, then add its last views.';
      return;
    }
    const views = this.scanner.recentCaptures;
    if (!views.length) {
      $('tr-hint').textContent = 'No recent views of a phone yet: point the camera at it for a moment.';
      return;
    }
    for (const v of views) this.trainer.addShot(label, v.emb, null, this.thumb(v.image));
    $('tr-hint').textContent = `Added the last ${views.length} live views of the phone.`;
  }

  private async train() {
    if (this.busy) return;
    if (!this.trainer.labels.size) {
      $('tr-hint').textContent = 'Capture at least one phone first.';
      return;
    }
    this.setBusy(true, 'Training…');
    const t0 = performance.now();
    this.liveLoss = [];
    let current = '';
    await this.trainer.train((p) => {
      if (p.label !== current) {
        current = p.label;
        this.liveLoss = [];
        this.focus = p.label;
      }
      if (p.phase === 'fit') this.liveLoss.push(p.loss);
      this.progress = p;
      const l = this.trainer.labels.get(p.label);
      $('tr-hint').textContent =
        p.phase === 'fit'
          ? `Training “${l ? displayName(l) : p.label}”: step ${p.step}/${p.steps}, loss ${p.loss.toFixed(3)}`
          : `Held-out check for “${l ? displayName(l) : p.label}”: retraining without photo ${p.step}/${p.steps}…`;
    });
    this.progress = null;
    this.mapDirty = true;
    this.scanner.refresh();
    this.onTrained();
    const n = this.trainer.heads.size;
    this.setBusy(false, `Trained ${n} phone${n === 1 ? '' : 's'} in ${((performance.now() - t0) / 1000).toFixed(1)} s. Point the camera at one to try it.`);
    this.renderMetrics();
  }

  // ── DOM panels ─────────────────────────────────────────────────────────────

  private renderGallery() {
    const t = this.trainer;
    const groups = [...t.labels.values()].map((l) => ({ id: l.id, name: displayName(l), sub: l.custom ? 'new phone' : (l.year ?? '') }));
    if (t.shotsOf(NEGATIVE).length) groups.push({ id: NEGATIVE, name: 'Not my phones', sub: 'counter-examples' });
    $('tr-gallery').innerHTML = groups.length
      ? groups
          .map((g) => {
            const shots = t.shotsOf(g.id);
            const state = g.id === NEGATIVE ? '' : t.heads.has(g.id) && !t.stale.has(g.id) ? '<em class="ok">trained</em>' : '<em class="todo">needs training</em>';
            return `<div class="tr-group" style="--c:${this.color(g.id)}">
              <div class="tr-gh"><i></i><b>${esc(g.name)}</b><small>${esc(String(g.sub))}</small><span>${shots.length} photo${shots.length === 1 ? '' : 's'}</span>${state}</div>
              <div class="tr-thumbs">${shots
                .map((s) => `<figure><img src="${s.thumb}" alt=""><button type="button" data-shot="${s.id}" aria-label="Remove photo">×</button></figure>`)
                .join('')}</div></div>`;
          })
          .join('')
      : '<p class="empty">No photos yet. Name a phone on the left, then capture it.</p>';
    const n = t.shots.length;
    $('tr-count').textContent = `${n} photo${n === 1 ? '' : 's'}`;
    ($('tr-train') as HTMLButtonElement).classList.toggle('pulse', t.needsTraining);
    $('tr-status').textContent = t.heads.size ? `${t.heads.size} phone${t.heads.size === 1 ? '' : 's'} trained` : 'no phones trained';

    const sel = $('tr-focus') as HTMLSelectElement;
    const opts = [...t.labels.values()];
    sel.innerHTML = opts.map((l) => `<option value="${l.id}">${esc(displayName(l))}</option>`).join('');
    if (!this.focus || !t.labels.has(this.focus)) this.focus = opts[opts.length - 1]?.id ?? null;
    if (this.focus) sel.value = this.focus;
  }

  private renderMetrics() {
    const t = this.trainer;
    const heads = [...t.heads.values()];
    $('tr-metrics').innerHTML = heads.length
      ? heads
          .map((h) => {
            const l = t.labels.get(h.label);
            return `<div class="tr-metric" style="--c:${this.color(h.label)}"><b>${esc(l ? displayName(l) : h.label)}</b>${t.stale.has(h.label) ? ' <em class="todo">outdated</em>' : ''}
              <span>${h.nPos} positives (incl. mirrored) vs ${h.nNeg} negatives</span>
              <span>train accuracy <b>${Math.round(h.trainAcc * 100)}%</b></span>
              <span>held-out <b>${h.heldOut.n ? `${h.heldOut.hit}/${h.heldOut.n}` : 'needs ≥ 3 photos'}</b></span>
              <span>synthetic other phones flagged <b>${h.falseAlarms.hit}/${h.falseAlarms.n}</b></span>
              <span>${(h.ms / 1000).toFixed(2)} s</span></div>`;
          })
          .join('')
      : '<p class="empty">Train to see the loss fall and the checks.</p>';
  }

  private renderDecision() {
    const e = this.score;
    const t = this.trainer;
    const el = $('tr-decision');
    if (!e) return;
    const zs = e.result.order[0];
    const zsName = displayName(this.classifier.classes[zs]);
    if (!t.heads.size) {
      el.innerHTML = `<p class="explain">Nothing trained yet. Right now the zero-shot model decides alone: <b>${esc(zsName)}</b> (${Math.round(e.result.smooth[zs] * 100)}%).</p>`;
      return;
    }
    const best = e.trained[0];
    const l = best ? t.labels.get(best.label) : undefined;
    const h = best ? t.heads.get(best.label) : undefined;
    const emb = e.result.embedding;
    let contrib = '';
    if (h) {
      const parts = Array.from(h.w, (w, k) => ({ k, c: w * emb[k] }))
        .sort((a, b) => Math.abs(b.c) - Math.abs(a.c))
        .slice(0, 8);
      const max = Math.max(...parts.map((p) => Math.abs(p.c)), 1e-6);
      contrib = `<div class="tr-contrib"><span class="mini-label">biggest terms of w·e = Σ wₖ·eₖ</span>${parts
        .map(
          (p) =>
            `<div><code>dim ${p.k}</code><i class="${p.c >= 0 ? 'pos' : 'neg'}" style="--w:${((Math.abs(p.c) / max) * 100).toFixed(0)}%"></i><code>${p.c >= 0 ? '+' : ''}${p.c.toFixed(2)}</code></div>`,
        )
        .join('')}</div>`;
    }
    const open = best && best.p > 0.5;
    const z = best ? best.z : 0;
    el.innerHTML = `
      <div class="tr-formula">
        <span class="mini-label">best-matching trained phone: ${esc(l ? displayName(l) : '—')}</span>
        <p><code>w·e + b</code> = <b>${z.toFixed(2)}</b> → <code>P = σ(${z.toFixed(2)})</code> = <b>${Math.round((best?.raw ?? 0) * 100)}%</b>
        ${
          open
            ? `<span class="ok">above 80% (averaged over frames) → <b>${esc(l ? displayName(l) : '')}</b> wins</span>`
            : `<span class="todo">below 80% → the zero-shot model decides: <b>${esc(zsName)}</b></span>`
        }</p>
        <div class="tr-gates">${e.trained
          .slice(0, 5)
          .map((g) => {
            const gl = t.labels.get(g.label);
            return `<div style="--c:${this.color(g.label)}"><span>${esc(gl ? displayName(gl) : g.label)}</span><i style="--w:${(g.raw * 100).toFixed(1)}%"></i><u></u><code>${Math.round(g.raw * 100)}%</code></div>`;
          })
          .join('')}</div>
        <span class="caption">Marker = the 80% threshold (logit ${GATE.toFixed(2)}).</span>
      </div>${contrib}`;
  }

  // ── canvases ───────────────────────────────────────────────────────────────

  render(now: number) {
    if (this.visible.has('tr-preview') && now - this.lastPreview > 50) {
      this.lastPreview = now;
      this.drawPreview(now);
    }
    if (this.visible.has('tr-emb')) this.drawEmbeddings();
    if (this.visible.has('tr-loss')) this.drawLoss();
    if (this.visible.has('tr-map')) this.drawMap();
  }

  private drawPreview(now: number) {
    const s = surface($('tr-preview') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    rrect(ctx, 0, 0, w, h, 12);
    ctx.save();
    ctx.clip();
    ctx.fillStyle = C.faint;
    ctx.fillRect(0, 0, w, h);
    if (!this.source.ready) {
      text(ctx, 'start the camera to capture', w / 2, h / 2, { align: 'center', base: 'middle', color: C.muted, size: 11 });
      ctx.restore();
      return;
    }
    const { width: W, height: H } = this.source;
    const fit = drawCover(ctx, this.source.element, W, H, 0, 0, w, h);
    const region = this.scanner.region(now);
    if (region) {
      ctx.strokeStyle = now < this.flashUntil ? '#fff' : C.g400;
      ctx.lineWidth = now < this.flashUntil ? 4 : 2;
      ctx.setLineDash([6, 5]);
      const x = fit.ox + region.box.x * W * fit.s, y = fit.oy + region.box.y * H * fit.s;
      rrect(ctx, x, y, region.box.w * W * fit.s, region.box.h * H * fit.s, 10);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (now < this.flashUntil) {
      ctx.fillStyle = 'rgba(255,255,255,0.35)';
      ctx.fillRect(0, 0, w, h);
    }
    ctx.restore();
    text(ctx, 'captured area', 10, h - 10, { size: 10, weight: 700, color: '#fff' });
  }

  private drawEmbeddings() {
    const canvas = $('tr-emb') as HTMLCanvasElement;
    const shots = this.trainer.shots.slice(-9);
    const live = this.score?.result.embedding;
    const rows = [...shots.map((x) => ({ v: x.emb, label: x.label, thumb: x.thumb })), ...(live ? [{ v: live, label: 'live', thumb: '' }] : [])];
    // one 24 px row per photo (+ the live frame)
    const want = `${Math.max(64, rows.length * 24 + 4)}px`;
    if (canvas.style.height !== want) canvas.style.height = want;
    const s = surface(canvas);
    if (!s) return;
    const { ctx, w, h } = s;
    if (!rows.length) {
      text(ctx, 'captured photos appear here as 768 numbers each', w / 2, h / 2, { align: 'center', base: 'middle', color: C.muted, size: 11 });
      return;
    }
    const rh = Math.min(26, (h - 4) / rows.length);
    const tw = rh * 1.1;
    const D = rows[0].v.length;
    const scale = Math.sqrt(D) / 2.2;
    rows.forEach((r, i) => {
      const y = i * rh;
      if (r.thumb) {
        const img = this.imgCache(r.thumb);
        if (img.complete) ctx.drawImage(img, 0, y + 1, tw - 3, rh - 2);
      } else text(ctx, 'live', tw / 2 - 2, y + rh / 2 + 1, { size: 9, weight: 700, color: C.p600, align: 'center', base: 'middle' });
      ctx.fillStyle = r.label === 'live' ? C.p500 : this.color(r.label);
      ctx.fillRect(tw, y + 1, 3, rh - 2);
      const x0 = tw + 6, bw = (w - x0) / D;
      for (let k = 0; k < D; k++) {
        ctx.fillStyle = diverging(r.v[k] * scale);
        ctx.fillRect(x0 + k * bw, y + 1, bw + 0.4, rh - 2);
      }
    });
  }

  private imgCache(src: string) {
    let img = this.imgs.get(src);
    if (!img) {
      img = new Image();
      img.src = src;
      this.imgs.set(src, img);
      if (this.imgs.size > 300) this.imgs.delete(this.imgs.keys().next().value!);
    }
    return img;
  }

  private drawLoss() {
    const s = surface($('tr-loss') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    const series = [...this.trainer.heads.values()]
      .filter((hd) => !this.progress || hd.label !== this.progress.label)
      .map((hd) => ({ label: hd.label, loss: hd.loss, total: hd.loss.length }));
    if (this.progress) series.push({ label: this.progress.label, loss: this.liveLoss, total: STEPS });
    ctx.fillStyle = C.faint;
    rrect(ctx, 0, 0, w, h, 10);
    ctx.fill();
    if (!series.length || !series.some((x) => x.loss.length)) {
      text(ctx, 'loss per step appears here while training', w / 2, h / 2, { align: 'center', base: 'middle', color: C.muted, size: 11 });
      return;
    }
    // zoom the axis onto the range the loss actually covers
    const all = series.flatMap((x) => x.loss);
    const hi = Math.max(...all), lo = Math.min(...all);
    const pad = (hi - lo) * 0.08 || hi * 0.05 || 0.01;
    const max = hi + pad, min = Math.max(0, lo - pad);
    const pl = 40, pr = 8, pt = 16, pb = 18;
    const X = (i: number, n: number) => pl + (i / Math.max(n - 1, 1)) * (w - pl - pr);
    const Y = (v: number) => pt + (1 - (v - min) / (max - min)) * (h - pt - pb);
    ctx.strokeStyle = C.line;
    ctx.lineWidth = 1;
    for (const v of [min, (min + max) / 2, max]) {
      ctx.beginPath();
      ctx.moveTo(pl, Y(v));
      ctx.lineTo(w - pr, Y(v));
      ctx.stroke();
      text(ctx, v.toFixed(3), pl - 4, Y(v) + 3, { size: 8.5, color: C.muted, align: 'right', mono: true });
    }
    text(ctx, `step → ${STEPS}`, w - pr, h - 4, { size: 9, color: C.muted, align: 'right' });
    text(ctx, 'loss (weighted cross-entropy + L2)', pl + 4, 3, { size: 9, color: C.muted, base: 'top' });
    for (const sr of series) {
      if (!sr.loss.length) continue;
      ctx.strokeStyle = this.color(sr.label);
      ctx.lineWidth = 2;
      ctx.beginPath();
      // stored curves are subsampled; spread them over the full step range
      const n = this.progress?.label === sr.label ? sr.total : sr.loss.length;
      sr.loss.forEach((v, i) => (i ? ctx.lineTo(X(i, n), Y(v)) : ctx.moveTo(X(i, n), Y(v))));
      ctx.stroke();
    }
  }

  private buildMap() {
    const t = this.trainer;
    const pseudo = t.pseudoNegatives();
    const pts: MapPoint[] = pseudo.map((v) => ({ x: 0, y: 0, v, kind: 'pseudo', label: '' }));
    for (const s of t.shots) pts.push({ x: 0, y: 0, v: s.emb, kind: s.label === NEGATIVE ? 'neg' : 'pos', label: s.label });
    const { mu, p1, p2 } = pca2(pts.map((p) => p.v));
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of pts) {
      const c = Float32Array.from(p.v, (x, k) => x - mu[k]);
      p.x = dot(c, p1);
      p.y = dot(c, p2);
      x0 = Math.min(x0, p.x);
      x1 = Math.max(x1, p.x);
      y0 = Math.min(y0, p.y);
      y1 = Math.max(y1, p.y);
    }
    const mx = (x1 - x0) * 0.08 || 0.1, my = (y1 - y0) * 0.08 || 0.1;
    this.map = { mu, p1, p2, pts, box: [x0 - mx, x1 + mx, y0 - my, y1 + my] };
    this.mapDirty = false;
  }

  private drawMap() {
    const s = surface($('tr-map') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    ctx.fillStyle = '#fbfaff';
    rrect(ctx, 0, 0, w, h, 12);
    ctx.fill();
    if (!this.trainer.shots.length) {
      text(ctx, 'capture photos to see them among 275 synthetic other phones', w / 2, h / 2, { align: 'center', base: 'middle', color: C.muted, size: 11 });
      return;
    }
    if (this.mapDirty || !this.map) this.buildMap();
    const m = this.map!;
    const [x0, x1, y0, y1] = m.box;
    const X = (x: number) => ((x - x0) / (x1 - x0)) * w;
    const Y = (y: number) => h - ((y - y0) / (y1 - y0)) * h;

    // decision region of the focused head (live weights while it trains), in this 2-D slice
    const label = this.progress?.label ?? this.focus;
    const head = label ? this.trainer.heads.get(label) : undefined;
    const wv = this.progress && this.progress.label === label ? this.progress.w : head?.w;
    const bv = this.progress && this.progress.label === label ? this.progress.b : head?.b;
    if (wv && bv !== undefined && label) {
      const a0 = dot(wv, m.mu) + bv - GATE, a1 = dot(wv, m.p1), a2 = dot(wv, m.p2);
      const cells = 48;
      const color = this.color(label);
      ctx.fillStyle = color + '22';
      for (let i = 0; i < cells; i++)
        for (let j = 0; j < cells; j++) {
          const u = x0 + ((i + 0.5) / cells) * (x1 - x0), v = y0 + ((j + 0.5) / cells) * (y1 - y0);
          if (a0 + a1 * u + a2 * v > 0) ctx.fillRect((i / cells) * w, h - ((j + 1) / cells) * h, w / cells + 0.5, h / cells + 0.5);
        }
      // the boundary line a0 + a1·u + a2·v = 0
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (Math.abs(a2) > Math.abs(a1)) {
        const vAt = (u: number) => -(a0 + a1 * u) / a2;
        ctx.moveTo(X(x0), Y(vAt(x0)));
        ctx.lineTo(X(x1), Y(vAt(x1)));
      } else {
        const uAt = (v: number) => -(a0 + a2 * v) / a1;
        ctx.moveTo(X(uAt(y0)), Y(y0));
        ctx.lineTo(X(uAt(y1)), Y(y1));
      }
      ctx.stroke();
    }

    // the live frame first, so the captured photos stay visible on top of it
    const live = this.score?.result.embedding;
    if (live) {
      const c = Float32Array.from(live, (x, k) => x - m.mu[k]);
      const px = X(dot(c, m.p1)), py = Y(dot(c, m.p2));
      ctx.strokeStyle = C.p600;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.moveTo(px - 14, py);
      ctx.lineTo(px - 9, py);
      ctx.moveTo(px + 9, py);
      ctx.lineTo(px + 14, py);
      ctx.moveTo(px, py - 14);
      ctx.lineTo(px, py - 9);
      ctx.moveTo(px, py + 9);
      ctx.lineTo(px, py + 14);
      ctx.stroke();
      text(ctx, 'live', px + 12, py - 11, { size: 10, weight: 700, color: C.p600 });
    }

    for (const p of m.pts) {
      const px = X(p.x), py = Y(p.y);
      const r = p.kind === 'pseudo' ? 2.2 : 4.5;
      ctx.fillStyle = p.kind === 'pseudo' ? 'rgba(195,177,255,0.55)' : p.kind === 'neg' ? '#5b5478' : this.color(p.label);
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
      if (wv && bv !== undefined && p.kind !== 'pseudo' && label) {
        // ring = the classifier's real verdict in 768-D, not the 2-D picture
        const yes = dot(wv, p.v) + bv - GATE > 0;
        ctx.strokeStyle = yes ? C.g500 : '#c9c3dc';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(px, py, r + 2.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }
}
