import { C, approach, mix, surface, text } from './canvas';

export const NODES = ['Camera', 'Detect', 'Tokens', 'Layers', 'Read-out', 'Match', 'Decide', 'Evidence'] as const;
export type NodeName = (typeof NODES)[number];

interface Packet {
  from: number;
  to: number;
  start: number;
  dur: number;
  color: string;
  size: number;
}

/**
 * The pipeline overview strip. Each real event (a detection pass, an encoder
 * call, an occlusion batch) sends packets along the edges it travelled, timed
 * with the measured latencies, so the strip shows true throughput.
 */
export class FlowStrip {
  private packets: Packet[] = [];
  private flash = new Float32Array(NODES.length);
  private metrics: string[] = NODES.map(() => '—');
  private active = new Float32Array(NODES.length);
  private last = performance.now();

  constructor(private canvas: HTMLCanvasElement) {}

  metric(node: NodeName, value: string) {
    this.metrics[NODES.indexOf(node)] = value;
  }

  /** Send a packet along consecutive nodes; `hopMs` per hop (array or single). */
  route(nodes: NodeName[], hopMs: number | number[], color: string, size = 3.5) {
    let t = performance.now();
    for (let i = 0; i < nodes.length - 1; i++) {
      const dur = Math.max(120, Array.isArray(hopMs) ? hopMs[i] ?? 160 : hopMs);
      this.packets.push({ from: NODES.indexOf(nodes[i]), to: NODES.indexOf(nodes[i + 1]), start: t, dur, color, size });
      t += dur;
    }
    if (this.packets.length > 160) this.packets.splice(0, this.packets.length - 160);
  }

  pulse(node: NodeName) {
    this.flash[NODES.indexOf(node)] = 1;
  }

  render(now: number) {
    const s = surface(this.canvas);
    if (!s) return;
    const { ctx, w, h } = s;
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;

    const n = NODES.length;
    const pad = Math.min(36, w * 0.06);
    const cy = Math.round(h * 0.36);
    const xs = NODES.map((_, i) => pad + (i * (w - 2 * pad)) / (n - 1));
    const r = Math.max(9, Math.min(13, w / 60));
    const compact = w < 520;

    // edges
    for (let i = 0; i < n - 1; i++) {
      ctx.strokeStyle = C.line;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xs[i] + r, cy);
      ctx.lineTo(xs[i + 1] - r, cy);
      ctx.stroke();
    }

    // packets
    this.packets = this.packets.filter((p) => now < p.start + p.dur + 40);
    for (const p of this.packets) {
      const t = (now - p.start) / p.dur;
      if (t < 0) continue;
      if (t >= 1) {
        this.flash[p.to] = 1;
        continue;
      }
      const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      const x = xs[p.from] + (xs[p.to] - xs[p.from]) * e;
      this.active[p.from] = this.active[p.to] = 1;
      const g = ctx.createRadialGradient(x, cy, 0, x, cy, p.size * 3.2);
      g.addColorStop(0, p.color);
      g.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, cy, p.size * 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(x, cy, p.size, 0, Math.PI * 2);
      ctx.fill();
    }

    // nodes
    for (let i = 0; i < n; i++) {
      this.flash[i] = approach(this.flash[i], 0, dt, 4);
      this.active[i] = approach(this.active[i], 0, dt, 2);
      const f = this.flash[i];
      const x = xs[i];
      if (f > 0.02) {
        ctx.fillStyle = `rgba(134,224,182,${0.35 * f})`;
        ctx.beginPath();
        ctx.arc(x, cy, r + 7 * f, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = mix('#ffffff', '#dff7ec', f);
      ctx.strokeStyle = mix(C.p300, C.g400, f);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      text(ctx, String(i + 1), x, cy + 0.5, { size: r * 0.95, weight: 700, color: mix(C.p600, C.g600, f), align: 'center', base: 'middle' });
      text(ctx, NODES[i], x, cy + r + (compact ? 13 : 15), {
        size: compact ? 9.5 : 11.5,
        weight: 650,
        color: C.ink,
        align: 'center',
      });
      text(ctx, this.metrics[i], x, cy + r + (compact ? 25 : 30), {
        size: compact ? 8.5 : 10,
        color: C.ink2,
        align: 'center',
        mono: true,
      });
    }
  }
}
