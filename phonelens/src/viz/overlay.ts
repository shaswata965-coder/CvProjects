import { displayName } from '../lib/classifier';
import type { ScanView } from '../lib/scanner';
import type { SourceView } from '../lib/source';
import type { Box } from '../lib/types';
import { C, approach, rrect, surface, text } from './canvas';

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Draws the tracking box, scan area and label on top of the live video. */
export class Overlay {
  private shown: Rect | null = null;
  private last = performance.now();

  constructor(
    private canvas: HTMLCanvasElement,
    private source: SourceView,
    private scanner: ScanView,
  ) {}

  /** Normalised source box → canvas pixels, honouring object-fit and mirroring. */
  private map(b: Box, cw: number, ch: number): Rect {
    const W = this.source.width, H = this.source.height;
    const s = this.source.kind === 'image' ? Math.min(cw / W, ch / H) : Math.max(cw / W, ch / H);
    const ox = (cw - W * s) / 2, oy = (ch - H * s) / 2;
    let x = ox + b.x * W * s;
    const w = b.w * W * s;
    if (this.source.mirrored) x = cw - x - w;
    return { x, y: oy + b.y * H * s, w, h: b.h * H * s };
  }

  render(now: number) {
    const s = surface(this.canvas);
    if (!s) return;
    const { ctx, w, h } = s;
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    if (!this.source.ready) return;

    const sc = this.scanner;
    const region = sc.region();
    const id = sc.lastScore?.id;
    const identified = sc.state === 'identified' && id;

    if (!sc.tracked && region) {
      // centre square: chosen by the user, or auto mode's fallback when the detector sees no phone
      const r = this.map(region.box, w, h);
      ctx.save();
      ctx.fillStyle = sc.mode === 'center' ? 'rgba(42,35,66,0.28)' : 'rgba(42,35,66,0.12)';
      ctx.fillRect(0, 0, w, h);
      ctx.globalCompositeOperation = 'destination-out';
      rrect(ctx, r.x, r.y, r.w, r.h, 22);
      ctx.fill();
      ctx.restore();
      this.brackets(ctx, r, identified ? C.g300 : '#ffffff', now, 0);
    } else if (sc.tracked) {
      const target = this.map(sc.tracked, w, h);
      if (!this.shown) this.shown = { ...target };
      for (const k of ['x', 'y', 'w', 'h'] as const) this.shown[k] = approach(this.shown[k], target[k], dt, 14);
      const r = this.shown;
      if (region) {
        const q = this.map(region.box, w, h);
        ctx.setLineDash([5, 6]);
        ctx.strokeStyle = 'rgba(255,255,255,0.45)';
        ctx.lineWidth = 1.2;
        rrect(ctx, q.x, q.y, q.w, q.h, 14);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = identified ? 'rgba(134,224,182,0.10)' : 'rgba(195,177,255,0.10)';
      rrect(ctx, r.x, r.y, r.w, r.h, 16);
      ctx.fill();
      this.brackets(ctx, r, null, now, identified ? 0 : 1);
      if (!identified) this.sweep(ctx, r, now);
      const score = sc.target?.score;
      const label = identified ? `${displayName(id.cls)}${id.cls.year ? ` · ${id.cls.year}` : ''}` : score ? `phone ${Math.round(score * 100)}%` : 'phone';
      this.chip(ctx, label, r, w, !!identified);
    } else {
      this.shown = null;
      const side = Math.min(w, h) * 0.5;
      const breathe = 1 + 0.03 * Math.sin(now / 420);
      const sw = side * 0.62 * breathe, sh = side * breathe;
      this.brackets(ctx, { x: (w - sw) / 2, y: (h - sh) / 2, w: sw, h: sh }, 'rgba(255,255,255,0.75)', now, 0);
    }
  }

  private brackets(ctx: CanvasRenderingContext2D, r: Rect, color: string | null, now: number, glow: number) {
    const L = Math.max(14, Math.min(r.w, r.h) * 0.22);
    const rad = 14;
    ctx.save();
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    if (color) ctx.strokeStyle = color;
    else {
      const g = ctx.createLinearGradient(r.x, r.y, r.x + r.w, r.y + r.h);
      g.addColorStop(0, '#b9a6ff');
      g.addColorStop(1, '#7fe0b5');
      ctx.strokeStyle = g;
    }
    if (glow) {
      ctx.shadowColor = 'rgba(164,140,255,0.8)';
      ctx.shadowBlur = 10 + 4 * Math.sin(now / 200);
    }
    const corners: [number, number, number, number][] = [
      [r.x, r.y, 1, 1],
      [r.x + r.w, r.y, -1, 1],
      [r.x, r.y + r.h, 1, -1],
      [r.x + r.w, r.y + r.h, -1, -1],
    ];
    for (const [x, y, sx, sy] of corners) {
      ctx.beginPath();
      ctx.moveTo(x, y + sy * L);
      ctx.lineTo(x, y + sy * rad);
      ctx.quadraticCurveTo(x, y, x + sx * rad, y);
      ctx.lineTo(x + sx * L, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  private sweep(ctx: CanvasRenderingContext2D, r: Rect, now: number) {
    const t = (now / 1400) % 1;
    const y = r.y + (0.5 - 0.5 * Math.cos(t * Math.PI * 2)) * r.h;
    ctx.save();
    rrect(ctx, r.x, r.y, r.w, r.h, 16);
    ctx.clip();
    const g = ctx.createLinearGradient(0, y - 26, 0, y);
    g.addColorStop(0, 'rgba(134,224,182,0)');
    g.addColorStop(1, 'rgba(134,224,182,0.35)');
    ctx.fillStyle = g;
    ctx.fillRect(r.x, y - 26, r.w, 26);
    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    ctx.fillRect(r.x + 6, y - 1, r.w - 12, 2);
    ctx.restore();
  }

  private chip(ctx: CanvasRenderingContext2D, label: string, r: Rect, w: number, ok: boolean) {
    ctx.font = '700 13px "Plus Jakarta Sans", sans-serif';
    const tw = ctx.measureText(label).width + 30;
    const x = Math.min(Math.max(r.x + r.w / 2 - tw / 2, 8), w - tw - 8);
    const y = r.y - 38 < 6 ? r.y + r.h + 10 : r.y - 38;
    ctx.save();
    ctx.shadowColor = 'rgba(60,40,120,0.25)';
    ctx.shadowBlur = 14;
    ctx.fillStyle = 'rgba(255,255,255,0.96)';
    rrect(ctx, x, y, tw, 28, 14);
    ctx.fill();
    ctx.restore();
    ctx.fillStyle = ok ? C.g400 : C.p400;
    ctx.beginPath();
    ctx.arc(x + 14, y + 14, 4, 0, Math.PI * 2);
    ctx.fill();
    text(ctx, label, x + 24, y + 18.5, { size: 13, weight: 700, color: C.ink });
  }
}
