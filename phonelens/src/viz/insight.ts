import { displayName, type Classifier } from '../lib/classifier';
import { isPhoneLabel } from '../lib/detector';
import type { CropEvent, DetectEvent, EvidenceEvent, Scanner, ScoreEvent } from '../lib/scanner';
import type { FrameSource } from '../lib/source';
import { C, approach, diverging, drawContain, drawCover, mix, rrect, surface, text } from './canvas';
import { FlowStrip } from './flow';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const pct = (p: number) => `${(p * 100).toFixed(p >= 0.995 ? 0 : 1)}%`;
const ms = (v: number) => (v >= 100 ? `${v.toFixed(0)} ms` : `${v.toFixed(1)} ms`);

const EMBED_COLS = 32;
const PURPLE_PKT = 'rgba(139,108,246,0.95)';
const GREEN_PKT = 'rgba(52,179,126,0.95)';

/** Renders the "Inside the model" column from live scanner events. */
export class Insight {
  private flow = new FlowStrip($('flow') as HTMLCanvasElement);
  private visible = new Set<string>();
  private lastThumb = 0;
  private lastT = performance.now();

  private detect: DetectEvent | null = null;
  private crop: CropEvent | null = null;
  private cropCanvas = document.createElement('canvas');
  private score: ScoreEvent | null = null;
  private evidence: EvidenceEvent | null = null;
  private evidenceCanvas = document.createElement('canvas');

  // animated state
  private embedShown = new Float32Array(512);
  private embedTarget = new Float32Array(512);
  private spectrumShown: number[] = [];
  private probShown: number[] = [];
  private mapSize: Float32Array;
  private probe: [number, number] | null = null;
  private probeTarget: [number, number] | null = null;
  private trail: [number, number][] = [];
  private yearShown = new Map<string, number>();
  private history: { p: number; top: number }[] = [];
  private brandCentroids: { brand: string; x: number; y: number; n: number }[] = [];
  private years: string[];

  constructor(
    private scanner: Scanner,
    private source: FrameSource,
    private classifier: Classifier,
  ) {
    this.mapSize = new Float32Array(classifier.size);
    this.cropCanvas.width = this.cropCanvas.height = 256;
    this.evidenceCanvas.width = this.evidenceCanvas.height = 256;
    const ys = new Set(classifier.classes.filter((c) => c.year).map((c) => String(c.year)));
    this.years = [...ys].sort();
    this.computeCentroids();

    $('match-n').textContent = String(classifier.size);
    $('match-tag').textContent = `cosine vs ${classifier.size} prototypes`;
    this.updateMemory();

    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => (e.isIntersecting ? this.visible.add(e.target.id) : this.visible.delete(e.target.id))),
      { rootMargin: '80px' },
    );
    document.querySelectorAll('.stage, .flow-wrap').forEach((el) => {
      if (!el.id) el.id = 'flow-wrap';
      io.observe(el);
    });

    scanner.events.on('detect', (e) => this.onDetect(e));
    scanner.events.on('crop', (e) => this.onCrop(e));
    scanner.events.on('encodeStart', (e) => {
      if (e.kind === 'evidence') this.flow.route(['Decide', 'Evidence'], 220, GREEN_PKT, 5);
    });
    scanner.events.on('score', (e) => this.onScore(e));
    scanner.events.on('evidence', (e) => this.onEvidence(e));
    scanner.events.on('reset', () => {
      this.evidence = null;
      this.trail = [];
      $('evidence-batch').textContent = '—';
      $('evidence-ms').textContent = '—';
      $('evidence-note').textContent = 'Waiting for a steady view of the phone…';
    });
  }

  updateMemory() {
    const n = this.classifier.taughtCount;
    $('match-memory').textContent = n ? `${n} (${this.classifier.taughtClasses} phones)` : '0';
  }

  setEncoderInfo(device: string, dtype: string) {
    $('encode-tag').textContent = `MobileCLIP-S0 · ${dtype} · ${device === 'webgpu' ? 'WebGPU' : 'WASM'}`;
  }

  // ── event intake ──────────────────────────────────────────────────────────

  private onDetect(e: DetectEvent) {
    this.detect = e;
    this.flow.route(['Camera', 'Detect'], Math.max(e.ms, 60), PURPLE_PKT, 3);
    this.flow.metric('Detect', ms(e.ms));
    if (this.source.ready) this.flow.metric('Camera', `${this.source.width}×${this.source.height}`);
    $('detect-ms').textContent = ms(e.ms);
    const phone = e.detections.filter((d) => isPhoneLabel(d.label)).sort((a, b) => b.score - a.score)[0];
    $('detect-phone').textContent = phone ? `${phone.label} ${pct(phone.score)}` : 'not found';
    const list = $('detect-list');
    const top = [...e.detections].sort((a, b) => b.score - a.score).slice(0, 4);
    list.innerHTML = top.length
      ? top
          .map(
            (d) =>
              `<li class="${isPhoneLabel(d.label) ? 'is-phone' : ''}"><span>${d.label}</span><i style="--w:${(d.score * 100).toFixed(0)}%"></i><b>${d.score.toFixed(2)}</b></li>`,
          )
          .join('')
      : '<li class="empty">no objects above 0.15</li>';
    $('capture-fps').textContent = `${this.scanner.detectRate.hz.toFixed(1)} Hz`;
  }

  private onCrop(e: CropEvent) {
    this.crop = e;
    this.cropCanvas.getContext('2d')!.putImageData(e.prepared.image, 0, 0);
    const { mean, std } = e.prepared.stats;
    $('tensor-mean').textContent = mean.map((v) => v.toFixed(2)).join(' · ');
    $('tensor-std').textContent = std.map((v) => v.toFixed(2)).join(' · ');
    this.flow.route(['Detect', 'Crop'], 140, GREEN_PKT, 4);
    this.flow.metric('Crop', `${Math.round(e.prepared.region.side)}px→256`);
  }

  private onScore(e: ScoreEvent) {
    const prev = this.score;
    this.score = e;
    const r = e.result;
    // flow: crop → encode (encoder latency) → match → decide
    this.flow.route(['Crop', 'Encode', 'Match', 'Decide'], [Math.max(e.ms, 120), 140, 140], GREEN_PKT, 4);
    this.flow.metric('Encode', ms(e.ms));
    this.flow.metric('Match', `${this.classifier.size}×${this.classifier.dims}`);
    this.flow.metric('Decide', e.id ? pct(e.id.pModel) : '—');

    // encode
    const scale = Math.sqrt(r.embedding.length);
    if (this.embedTarget.length !== r.embedding.length) {
      this.embedTarget = new Float32Array(r.embedding.length);
      this.embedShown = new Float32Array(r.embedding.length);
    }
    for (let i = 0; i < r.embedding.length; i++) this.embedTarget[i] = (r.embedding[i] * scale) / 2.2;
    $('encode-ms').textContent = ms(e.ms);
    $('encode-norm').textContent = r.rawNorm.toFixed(3);
    $('encode-drift').textContent = e.drift === null ? '—' : e.drift.toFixed(3);

    // match
    const sorted = [...r.sims].sort((a, b) => b - a);
    $('match-best').textContent = sorted[0].toFixed(4);
    $('match-margin').textContent = `+${(sorted[0] - sorted[1]).toFixed(4)}`;
    const cls = this.classifier.classes;
    let px = 0, py = 0, mass = 0;
    cls.forEach((c, i) => {
      px += c.xy[0] * r.smooth[i];
      py += c.xy[1] * r.smooth[i];
      mass += r.smooth[i];
    });
    if (mass > 0) this.probeTarget = [px / mass, py / mass];

    // decide
    this.renderTopK(e);
    const top = e.id?.index ?? -1;
    this.history.push({ p: e.id?.pModel ?? 0, top });
    if (this.history.length > 80) this.history.shift();
    if (!prev) this.yearShown.clear();
  }

  private onEvidence(e: EvidenceEvent) {
    this.evidence = e;
    this.evidenceCanvas.getContext('2d')!.putImageData(e.image, 0, 0);
    $('evidence-batch').textContent = `${e.done}/${e.passes} passes`;
    $('evidence-ms').textContent = ms(e.ms);
    const c = this.classifier.classes[e.classIdx];
    $('evidence-note').innerHTML = `Which parts make the model say <b>${displayName(c)}</b>? Each of the ${e.passes} tiles is greyed out in turn and the crop re-encoded; the number is the drop in log-probability. <span class="g">Green</span> tiles support the answer, <span class="p">purple</span> ones argue against it.`;
    this.flow.metric('Evidence', `${e.done}/${e.passes}`);
  }

  private renderTopK(e: ScoreEvent) {
    const r = e.result;
    const cls = this.classifier.classes;
    const ol = $('topk');
    const rows = r.order.slice(0, 5).map((i, rank) => {
      const c = cls[i];
      const mem = r.memory[i] > 0.05 ? `<span class="mem" title="boost from taught examples">+${r.memory[i].toFixed(1)}</span>` : '';
      return `<li class="${rank === 0 ? 'first' : ''}">
        <span class="name">${displayName(c)}${c.year ? `<small>${c.year}</small>` : ''}${mem}</span>
        <span class="bar"><i style="width:${(r.smooth[i] * 100).toFixed(1)}%"></i><u style="left:${(r.probs[i] * 100).toFixed(1)}%" title="this frame"></u></span>
        <span class="num">${pct(r.smooth[i])}</span>
        <span class="cos">cos ${r.sims[i].toFixed(3)}</span>
      </li>`;
    });
    ol.innerHTML = rows.join('');

    $('gates').innerHTML = r.gates
      .map((g) => {
        const [a, b] = g.options;
        return `<div class="gate"><span class="q">${g.question}</span>
          <span class="gbar"><i style="width:${(a.p * 100).toFixed(1)}%"></i></span>
          <span class="gl"><b>${a.label}</b> ${Math.round(a.p * 100)}% · ${b.label} ${Math.round(b.p * 100)}%</span></div>`;
      })
      .join('');
  }

  private computeCentroids() {
    const acc = new Map<string, { x: number; top: number; bottom: number; n: number }>();
    for (const c of this.classifier.classes) {
      const a = acc.get(c.brand) ?? { x: 0, top: 1, bottom: 0, n: 0 };
      a.x += c.xy[0];
      a.top = Math.min(a.top, c.xy[1]);
      a.bottom = Math.max(a.bottom, c.xy[1]);
      a.n++;
      acc.set(c.brand, a);
    }
    // Brand name just above its cluster (or below, if the cluster hugs the top).
    this.brandCentroids = [...acc]
      .filter(([, a]) => a.n >= 2)
      .map(([brand, a]) => ({ brand, x: a.x / a.n, y: a.top > 0.1 ? a.top - 0.05 : a.bottom + 0.06, n: a.n }));
  }

  // ── rendering ─────────────────────────────────────────────────────────────

  render(now: number) {
    const dt = Math.min((now - this.lastT) / 1000, 0.1);
    this.lastT = now;
    const vis = (id: string) => this.visible.has(id);

    if (vis('flow-wrap')) this.flow.render(now);
    if (now - this.lastThumb > 66) {
      this.lastThumb = now;
      if (vis('st-capture')) this.drawCapture();
      if (vis('st-detect')) this.drawDetect();
    }
    if (vis('st-tensor')) this.drawTensor();
    if (vis('st-encode')) this.drawEmbedding(dt);
    if (vis('st-match')) {
      this.drawMap(dt);
      this.drawSpectrum(dt);
    }
    if (vis('st-decide')) {
      this.drawBrands();
      this.drawYears(dt);
      this.drawStability();
    }
    if (vis('st-evidence')) this.drawEvidence();
  }

  private sourceReady() {
    return this.source.ready && this.source.width > 0;
  }

  private drawCapture() {
    const s = surface($('cv-capture') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    rrect(ctx, 0, 0, w, h, 10);
    ctx.save();
    ctx.clip();
    ctx.fillStyle = C.faint;
    ctx.fillRect(0, 0, w, h);
    if (this.sourceReady()) {
      const { width: W, height: H } = this.source;
      drawContain(ctx, this.source.element, W, H, 0, 0, w, h);
      $('capture-res').textContent = `${W}×${H}`;
      $('capture-tag').textContent = this.source.kind === 'camera' ? (this.source.facing === 'user' ? 'front camera' : 'rear camera') : this.source.kind;
    }
    ctx.restore();
  }

  private drawDetect() {
    const s = surface($('cv-detect') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    rrect(ctx, 0, 0, w, h, 10);
    ctx.save();
    ctx.clip();
    ctx.fillStyle = C.faint;
    ctx.fillRect(0, 0, w, h);
    if (this.sourceReady()) {
      const { width: W, height: H } = this.source;
      const fit = drawContain(ctx, this.source.element, W, H, 0, 0, w, h);
      ctx.fillStyle = 'rgba(250,248,255,0.55)';
      ctx.fillRect(0, 0, w, h);
      for (const d of this.detect?.detections ?? []) {
        const isPhone = isPhoneLabel(d.label);
        const x = fit.ox + d.box.x * fit.dw, y = fit.oy + d.box.y * fit.dh;
        const bw = d.box.w * fit.dw, bh = d.box.h * fit.dh;
        ctx.strokeStyle = isPhone ? C.g500 : C.p400;
        ctx.lineWidth = isPhone ? 2.2 : 1.3;
        ctx.setLineDash(isPhone ? [] : [4, 3]);
        rrect(ctx, x, y, bw, bh, 4);
        ctx.stroke();
        ctx.setLineDash([]);
        const label = `${d.label} ${d.score.toFixed(2)}`;
        ctx.font = '600 9.5px "Plus Jakarta Sans", sans-serif';
        const tw = ctx.measureText(label).width + 8;
        const ly = y > 14 ? y - 14 : y + 1;
        ctx.fillStyle = isPhone ? C.g500 : C.p400;
        rrect(ctx, x, ly, tw, 13, 4);
        ctx.fill();
        text(ctx, label, x + 4, ly + 9.5, { size: 9.5, weight: 600, color: '#fff' });
      }
    }
    ctx.restore();
  }

  private drawTensor() {
    const s = surface($('cv-tensor') as HTMLCanvasElement);
    const hs = surface($('cv-hist') as HTMLCanvasElement);
    if (!s || !hs) return;
    {
      const { ctx, w, h } = s;
      rrect(ctx, 0, 0, w, h, 10);
      ctx.save();
      ctx.clip();
      ctx.fillStyle = C.faint;
      ctx.fillRect(0, 0, w, h);
      if (this.crop) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(this.cropCanvas, 0, 0, w, h);
        // 8×8 patch grid, to hint that this is a tensor of numbers
        ctx.strokeStyle = 'rgba(255,255,255,0.35)';
        ctx.lineWidth = 1;
        for (let i = 1; i < 8; i++) {
          ctx.beginPath();
          ctx.moveTo((i * w) / 8, 0);
          ctx.lineTo((i * w) / 8, h);
          ctx.moveTo(0, (i * h) / 8);
          ctx.lineTo(w, (i * h) / 8);
          ctx.stroke();
        }
      } else {
        text(ctx, 'waiting for a crop', w / 2, h / 2, { align: 'center', base: 'middle', color: C.muted, size: 10 });
      }
      ctx.restore();
    }
    {
      const { ctx, w, h } = hs;
      ctx.fillStyle = C.faint;
      rrect(ctx, 0, 0, w, h, 10);
      ctx.fill();
      if (!this.crop) return;
      const hist = this.crop.prepared.stats.hist;
      const max = Math.max(...hist.flatMap((a) => Array.from(a)), 1);
      const colors = ['rgba(240,120,150,', 'rgba(52,179,126,', 'rgba(115,83,230,'];
      const pad = 6;
      hist.forEach((bins, c) => {
        ctx.beginPath();
        ctx.moveTo(pad, h - pad);
        bins.forEach((v, i) => {
          const x = pad + (i / (bins.length - 1)) * (w - 2 * pad);
          ctx.lineTo(x, h - pad - Math.sqrt(v / max) * (h - 2 * pad - 10));
        });
        ctx.lineTo(w - pad, h - pad);
        ctx.closePath();
        ctx.fillStyle = colors[c] + '0.16)';
        ctx.fill();
        ctx.strokeStyle = colors[c] + '0.9)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });
      text(ctx, '0', pad, 12, { size: 9, color: C.muted, mono: true });
      text(ctx, '1', w - pad, 12, { size: 9, color: C.muted, mono: true, align: 'right' });
      text(ctx, 'R G B histogram', w / 2, 12, { size: 9, color: C.muted, align: 'center' });
    }
  }

  private drawEmbedding(dt: number) {
    const s = surface($('cv-embed') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    const n = this.embedShown.length;
    const cols = EMBED_COLS;
    const rows = Math.ceil(n / cols);
    const gap = 1.5;
    const cw = (w - gap * (cols - 1)) / cols;
    const ch = (h - 14 - gap * (rows - 1)) / rows;
    for (let i = 0; i < n; i++) {
      this.embedShown[i] = approach(this.embedShown[i], this.embedTarget[i], dt, 10);
      const x = (i % cols) * (cw + gap);
      const y = Math.floor(i / cols) * (ch + gap);
      ctx.fillStyle = this.score ? diverging(this.embedShown[i]) : C.faint;
      rrect(ctx, x, y, cw, ch, Math.min(2.5, cw / 3));
      ctx.fill();
    }
    text(ctx, `${n} dimensions · purple < 0 < green`, 0, h - 2, { size: 9.5, color: C.muted });
    text(ctx, this.score ? 'L2-normalised' : 'waiting', w, h - 2, { size: 9.5, color: C.muted, align: 'right' });
  }

  private drawMap(dt: number) {
    const s = surface($('cv-map') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    ctx.fillStyle = '#fbfaff';
    rrect(ctx, 0, 0, w, h, 12);
    ctx.fill();
    const cls = this.classifier.classes;
    const r = this.score?.result;
    const X = (v: number) => 8 + v * (w - 16);
    const Y = (v: number) => 8 + v * (h - 16);

    for (const b of this.brandCentroids) {
      const hot = b.brand === this.score?.id?.brand;
      text(ctx, b.brand, X(b.x), Y(b.y), { size: 10.5, weight: 700, color: hot ? 'rgba(92,63,198,0.75)' : 'rgba(115,83,230,0.32)', align: 'center', base: 'middle' });
    }

    const topSet = new Set(r ? r.order.slice(0, 5) : []);
    const topBrand = this.score?.id?.brand;
    const mass = 1;

    // links from probe to top-5
    if (r && this.probe) {
      for (const i of topSet) {
        const c = cls[i];
        if (!c.xy) continue;
        const p = r.smooth[i] / mass;
        ctx.strokeStyle = `rgba(52,179,126,${0.15 + 0.75 * Math.sqrt(p)})`;
        ctx.lineWidth = 0.8 + 3 * p;
        ctx.beginPath();
        ctx.moveTo(X(this.probe[0]), Y(this.probe[1]));
        ctx.lineTo(X(c.xy[0]), Y(c.xy[1]));
        ctx.stroke();
      }
    }

    cls.forEach((c, i) => {
      if (!c.xy) return;
      const target = r ? Math.sqrt(r.smooth[i] / mass) : 0;
      this.mapSize[i] = approach(this.mapSize[i], target, dt, 8);
      const rad = 2.2 + 13 * this.mapSize[i];
      const isTop = topSet.has(i);
      ctx.fillStyle = isTop ? 'rgba(86,204,151,0.85)' : c.brand === topBrand ? 'rgba(164,140,255,0.75)' : 'rgba(195,177,255,0.5)';
      ctx.beginPath();
      ctx.arc(X(c.xy[0]), Y(c.xy[1]), rad, 0, Math.PI * 2);
      ctx.fill();
      if (isTop) {
        ctx.strokeStyle = C.g600;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    });

    // rank badges on the top-3 dots + a legend (labels would collide: the
    // best candidates are usually neighbours on the map)
    if (r) {
      const top3 = r.order.slice(0, 3);
      top3.forEach((i, k) => {
        const c = cls[i];
        const bx = X(c.xy[0]) + 7, by = Y(c.xy[1]) - 7;
        ctx.fillStyle = k === 0 ? C.g500 : C.p500;
        ctx.beginPath();
        ctx.arc(bx, by, 6.5, 0, Math.PI * 2);
        ctx.fill();
        text(ctx, String(k + 1), bx, by + 0.5, { size: 9, weight: 800, color: '#fff', align: 'center', base: 'middle' });
      });
      ctx.font = '600 10.5px "Plus Jakarta Sans", sans-serif';
      const rows = top3.map((i, k) => `${k + 1}  ${cls[i].model}  ${Math.round(r.smooth[i] * 100)}%`);
      const lw = Math.max(...rows.map((t) => ctx.measureText(t).width)) + 16;
      ctx.fillStyle = 'rgba(255,255,255,0.9)';
      rrect(ctx, 8, h - 8 - rows.length * 15 - 8, lw, rows.length * 15 + 8, 8);
      ctx.fill();
      ctx.strokeStyle = C.line;
      ctx.stroke();
      rows.forEach((t, k) =>
        text(ctx, t, 16, h - 8 - (rows.length - k) * 15 + 7, { size: 10.5, weight: k === 0 ? 700 : 600, color: k === 0 ? C.g600 : C.ink2 }),
      );
    }

    // probe (where the embedding "lands", as a probability-weighted position)
    if (this.probeTarget) {
      if (!this.probe) this.probe = [...this.probeTarget];
      this.probe[0] = approach(this.probe[0], this.probeTarget[0], dt, 5);
      this.probe[1] = approach(this.probe[1], this.probeTarget[1], dt, 5);
      const last = this.trail[this.trail.length - 1];
      if (!last || Math.hypot(last[0] - this.probe[0], last[1] - this.probe[1]) > 0.004) {
        this.trail.push([...this.probe]);
        if (this.trail.length > 40) this.trail.shift();
      }
      ctx.lineWidth = 2;
      for (let k = 1; k < this.trail.length; k++) {
        ctx.strokeStyle = `rgba(139,108,246,${(k / this.trail.length) * 0.5})`;
        ctx.beginPath();
        ctx.moveTo(X(this.trail[k - 1][0]), Y(this.trail[k - 1][1]));
        ctx.lineTo(X(this.trail[k][0]), Y(this.trail[k][1]));
        ctx.stroke();
      }
      const px = X(this.probe[0]), py = Y(this.probe[1]);
      const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 260);
      const g = ctx.createRadialGradient(px, py, 0, px, py, 18 + 4 * pulse);
      g.addColorStop(0, 'rgba(139,108,246,0.45)');
      g.addColorStop(1, 'rgba(139,108,246,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(px, py, 18 + 4 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.strokeStyle = C.p600;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else {
      text(ctx, 'each dot is a phone; the crop’s embedding will land among them', w / 2, h - 12, { size: 10, color: C.muted, align: 'center' });
    }
  }

  private drawSpectrum(dt: number) {
    const s = surface($('cv-spectrum') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    ctx.fillStyle = '#fbfaff';
    rrect(ctx, 0, 0, w, h, 10);
    ctx.fill();
    const r = this.score?.result;
    if (!r) {
      text(ctx, 'waiting for an embedding', w / 2, h / 2, { size: 10, color: C.muted, align: 'center', base: 'middle' });
      return;
    }
    const cls = this.classifier.classes;
    const idx = [...r.sims.keys()].sort((a, b) => r.sims[b] - r.sims[a]);
    const sims = idx.map((i) => r.sims[i]);
    const probs = idx.map((i) => r.probs[i]);
    const lo = Math.min(...sims), hi = Math.max(...sims);
    if (this.spectrumShown.length !== sims.length) {
      this.spectrumShown = sims.slice();
      this.probShown = probs.slice();
    }
    const pad = 6, top = 16, bottom = h - 14;
    const bw = (w - 2 * pad) / sims.length;
    const maxP = Math.max(...probs, 0.05);
    ctx.beginPath();
    for (let k = 0; k < sims.length; k++) {
      this.spectrumShown[k] = approach(this.spectrumShown[k], sims[k], dt, 10);
      this.probShown[k] = approach(this.probShown[k], probs[k], dt, 10);
      const v = (this.spectrumShown[k] - lo) / (hi - lo || 1);
      const bh = 4 + v * (bottom - top - 4);
      ctx.fillStyle = k === 0 ? C.g400 : cls[idx[k]].brand === this.score?.id?.brand ? 'rgba(139,108,246,0.6)' : 'rgba(195,177,255,0.55)';
      ctx.fillRect(pad + k * bw, bottom - bh, Math.max(bw - 0.6, 0.6), bh);
    }
    ctx.strokeStyle = C.g600;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let k = 0; k < sims.length; k++) {
      const x = pad + (k + 0.5) * bw;
      const y = bottom - (this.probShown[k] / maxP) * (bottom - top);
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    text(ctx, `cos ${hi.toFixed(3)}`, pad, 11, { size: 9, color: C.ink2, mono: true });
    text(ctx, `p max ${pct(maxP)}`, w - pad, 11, { size: 9, color: C.g600, mono: true, align: 'right' });
    text(ctx, `#1`, pad, h - 3, { size: 9, color: C.muted, mono: true });
    text(ctx, `cos ${lo.toFixed(3)}  #${sims.length}`, w - pad, h - 3, { size: 9, color: C.muted, mono: true, align: 'right' });
  }

  private drawBrands() {
    const s = surface($('cv-brands') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    const brands = this.score?.result.brands ?? [];
    rrect(ctx, 0, 0, w, h, 8);
    ctx.save();
    ctx.clip();
    ctx.fillStyle = C.faint;
    ctx.fillRect(0, 0, w, h);
    const shown = brands.slice(0, 4);
    const rest = 1 - shown.reduce((a, b) => a + b.p, 0);
    const segs = [...shown, ...(rest > 0.01 ? [{ key: 'other', p: rest }] : [])];
    const colors = [C.p400, C.g300, C.p200, C.g200, '#ece9f5'];
    let x = 0;
    segs.forEach((b, k) => {
      const bw = b.p * w;
      ctx.fillStyle = colors[k];
      ctx.fillRect(x, 0, bw, h);
      if (bw > 46) {
        text(ctx, `${b.key} ${Math.round(b.p * 100)}%`, x + 6, h / 2 + 0.5, { size: 10, weight: 650, color: k === 0 ? '#fff' : C.ink, base: 'middle' });
      }
      x += bw;
      ctx.fillStyle = '#fff';
      ctx.fillRect(x - 1, 0, 1, h);
    });
    ctx.restore();
  }

  private drawYears(dt: number) {
    const s = surface($('cv-years') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    const years = new Map((this.score?.result.years ?? []).map((y) => [y.key, y.p]));
    const n = this.years.length;
    const gap = 3;
    const bw = (w - gap * (n - 1)) / n;
    const best = this.score?.id?.year;
    this.years.forEach((y, k) => {
      const v = approach(this.yearShown.get(y) ?? 0, years.get(y) ?? 0, dt, 9);
      this.yearShown.set(y, v);
      const bh = 3 + v * (h - 18);
      const x = k * (bw + gap);
      ctx.fillStyle = C.faint;
      rrect(ctx, x, 0, bw, h - 13, 3);
      ctx.fill();
      ctx.fillStyle = y === best ? C.g400 : C.p300;
      rrect(ctx, x, h - 13 - bh, bw, bh, 3);
      ctx.fill();
      text(ctx, `'${y.slice(2)}`, x + bw / 2, h - 2, { size: 9, color: y === best ? C.g600 : C.muted, align: 'center', mono: true });
    });
  }

  private drawStability() {
    const s = surface($('cv-stability') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    ctx.fillStyle = C.faint;
    rrect(ctx, 0, 0, w, h, 8);
    ctx.fill();
    const hist = this.history;
    if (hist.length < 2) return;
    const N = 80;
    const X = (k: number) => w - ((hist.length - 1 - k) / (N - 1)) * w;
    const Y = (p: number) => h - 3 - p * (h - 6);
    ctx.beginPath();
    hist.forEach((d, k) => (k ? ctx.lineTo(X(k), Y(d.p)) : ctx.moveTo(X(k), Y(d.p))));
    ctx.lineTo(X(hist.length - 1), h);
    ctx.lineTo(X(0), h);
    ctx.closePath();
    const g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, 'rgba(134,224,182,0.55)');
    g.addColorStop(1, 'rgba(134,224,182,0.05)');
    ctx.fillStyle = g;
    ctx.fill();
    ctx.strokeStyle = C.g500;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    hist.forEach((d, k) => (k ? ctx.lineTo(X(k), Y(d.p)) : ctx.moveTo(X(k), Y(d.p))));
    ctx.stroke();
    hist.forEach((d, k) => {
      if (k && d.top !== hist[k - 1].top) {
        ctx.fillStyle = C.p500;
        ctx.beginPath();
        ctx.arc(X(k), Y(d.p), 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  private drawEvidence() {
    const s = surface($('cv-evidence') as HTMLCanvasElement);
    if (!s) return;
    const { ctx, w, h } = s;
    rrect(ctx, 0, 0, w, h, 10);
    ctx.save();
    ctx.clip();
    ctx.fillStyle = C.faint;
    ctx.fillRect(0, 0, w, h);
    const e = this.evidence;
    if (!e) {
      text(ctx, 'runs once a phone is in view', w / 2, h / 2, { size: 10, color: C.muted, align: 'center', base: 'middle' });
      ctx.restore();
      return;
    }
    drawCover(ctx, this.evidenceCanvas, 256, 256, 0, 0, w, h);
    const g = e.grid;
    const max = Math.max(...Array.from(e.deltas, (d) => (Number.isNaN(d) ? 0 : Math.abs(d))), 1e-3);
    const cw = w / g, ch = h / g;
    for (let k = 0; k < g * g; k++) {
      if (Number.isNaN(e.deltas[k])) {
        const pulse = k === e.done ? 0.25 + 0.2 * Math.sin(performance.now() / 150) : 0.18;
        ctx.fillStyle = `rgba(246,243,255,${0.55 + pulse})`;
        ctx.fillRect((k % g) * cw, Math.floor(k / g) * ch, cw, ch);
        continue;
      }
      const v = e.deltas[k] / max;
      ctx.fillStyle = diverging(v, 0.18 + 0.5 * Math.abs(v));
      ctx.fillRect((k % g) * cw, Math.floor(k / g) * ch, cw, ch);
      ctx.strokeStyle = 'rgba(255,255,255,0.6)';
      ctx.lineWidth = 1;
      ctx.strokeRect((k % g) * cw, Math.floor(k / g) * ch, cw, ch);
      if (cw > 34) {
        const label = `${e.deltas[k] >= 0 ? '+' : ''}${e.deltas[k].toFixed(2)}`;
        text(ctx, label, (k % g) * cw + cw - 4, Math.floor(k / g) * ch + ch - 5, {
          size: 9,
          mono: true,
          weight: 600,
          color: mix(C.ink, '#ffffff', 0.05),
          align: 'right',
        });
      }
    }
    ctx.restore();
  }
}
