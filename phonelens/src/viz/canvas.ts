/** Shared drawing helpers and the colour palette used by every visual. */

export const C = {
  ink: '#2a2342',
  ink2: '#5b5478',
  muted: '#9a94b4',
  line: '#e6e0fa',
  faint: '#f3f0fd',
  p200: '#dcd0ff',
  p300: '#c3b1ff',
  p400: '#a48cff',
  p500: '#8b6cf6',
  p600: '#7353e6',
  g200: '#b5eed3',
  g300: '#86e0b6',
  g400: '#56cc97',
  g500: '#34b37e',
  g600: '#23916a',
  white: '#ffffff',
};

export interface Surface {
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
}

/** Keeps the backing store in sync with the CSS size × devicePixelRatio. */
export function surface(canvas: HTMLCanvasElement): Surface | null {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(w * dpr);
  const H = Math.round(h * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

export function rrect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  const rr = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

const hex = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const NEG = hex('#8b6cf6');
const MID = hex('#fbfaff');
const POS = hex('#34b37e');

/** Diverging colour map: purple (−1) → near-white (0) → green (+1). */
export function diverging(v: number, alpha = 1): string {
  const t = Math.max(-1, Math.min(1, v));
  const [a, b] = t < 0 ? [MID, NEG] : [MID, POS];
  const k = Math.pow(Math.abs(t), 0.8);
  const c = a.map((x, i) => Math.round(x + (b[i] - x) * k));
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}

export function mix(c1: string, c2: string, t: number): string {
  const a = hex(c1), b = hex(c2);
  const c = a.map((x, i) => Math.round(x + (b[i] - x) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Frame-rate independent exponential approach. */
export const approach = (cur: number, target: number, dt: number, rate = 12) => cur + (target - cur) * (1 - Math.exp(-rate * dt));

export function text(
  ctx: CanvasRenderingContext2D,
  s: string,
  x: number,
  y: number,
  opts: { size?: number; weight?: number; color?: string; align?: CanvasTextAlign; base?: CanvasTextBaseline; mono?: boolean } = {},
) {
  const { size = 11, weight = 500, color = C.ink2, align = 'left', base = 'alphabetic', mono = false } = opts;
  ctx.font = `${weight} ${size}px ${mono ? '"JetBrains Mono", ui-monospace, monospace' : '"Plus Jakarta Sans", system-ui, sans-serif'}`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = base;
  ctx.fillText(s, x, y);
}

/** Draws `src` into (x, y, w, h) with object-fit: cover semantics. */
export function drawCover(ctx: CanvasRenderingContext2D, src: CanvasImageSource, sw: number, sh: number, x: number, y: number, w: number, h: number) {
  const s = Math.max(w / sw, h / sh);
  const cw = w / s, ch = h / s;
  ctx.drawImage(src, (sw - cw) / 2, (sh - ch) / 2, cw, ch, x, y, w, h);
  return { s, ox: x - ((sw - cw) / 2) * s, oy: y - ((sh - ch) / 2) * s };
}

/** Draws `src` into (x, y, w, h) with object-fit: contain semantics. */
export function drawContain(ctx: CanvasRenderingContext2D, src: CanvasImageSource, sw: number, sh: number, x: number, y: number, w: number, h: number) {
  const s = Math.min(w / sw, h / sh);
  const dw = sw * s, dh = sh * s;
  const ox = x + (w - dw) / 2, oy = y + (h - dh) / 2;
  ctx.drawImage(src, 0, 0, sw, sh, ox, oy, dw, dh);
  return { s, ox, oy, dw, dh };
}
