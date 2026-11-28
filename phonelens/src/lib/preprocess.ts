import type { ModelConfig } from './model';
import type { Box } from './types';

export interface Region {
  /** Square crop in normalised source coordinates. */
  box: Box;
  sx: number;
  sy: number;
  side: number;
}

export interface TensorStats {
  mean: [number, number, number];
  std: [number, number, number];
  /** 32-bin histograms per channel. */
  hist: [Uint32Array, Uint32Array, Uint32Array];
}

export interface Prepared {
  pixels: Float32Array;
  image: ImageData;
  stats: TensorStats;
  region: Region;
}

/**
 * Square crop around the phone (with some context), clamped to the frame.
 * A square avoids the centre-crop an image processor would otherwise do,
 * which on a tall phone would cut off the camera module.
 */
export function squareRegion(target: Box | null, W: number, H: number, margin = 1.2): Region {
  let cx: number, cy: number, side: number;
  if (target) {
    cx = (target.x + target.w / 2) * W;
    cy = (target.y + target.h / 2) * H;
    side = Math.max(target.w * W, target.h * H) * margin;
    side = Math.max(side, Math.min(W, H) * 0.25);
  } else {
    cx = W / 2;
    cy = H / 2;
    side = Math.min(W, H) * 0.72;
  }
  side = Math.min(side, W, H);
  const sx = Math.min(Math.max(cx - side / 2, 0), W - side);
  const sy = Math.min(Math.max(cy - side / 2, 0), H - side);
  return { sx, sy, side, box: { x: sx / W, y: sy / H, w: side / W, h: side / H } };
}

export class Preprocessor {
  private canvas = document.createElement('canvas');
  private ctx: CanvasRenderingContext2D;
  readonly size: number;
  private mean: [number, number, number];
  private std: [number, number, number];

  constructor(cfg: Pick<ModelConfig, 'size' | 'mean' | 'std'>) {
    this.size = cfg.size;
    this.mean = cfg.mean;
    this.std = cfg.std;
    this.canvas.width = this.canvas.height = this.size;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'high';
  }

  /** The value a grey (0.5) pixel takes after normalisation, per channel. */
  get grey(): [number, number, number] {
    return [0, 1, 2].map((c) => (0.5 - this.mean[c]) / this.std[c]) as [number, number, number];
  }

  /** Crop → resize to size² → CHW float32, normalised with the model's mean/std. */
  run(src: CanvasImageSource, region: Region): Prepared {
    const { ctx, size } = this;
    const PLANE = size * size;
    ctx.drawImage(src, region.sx, region.sy, region.side, region.side, 0, 0, size, size);
    const image = ctx.getImageData(0, 0, size, size);
    const d = image.data;
    const pixels = new Float32Array(3 * PLANE);
    const hist: [Uint32Array, Uint32Array, Uint32Array] = [new Uint32Array(32), new Uint32Array(32), new Uint32Array(32)];
    const sum = [0, 0, 0];
    const sq = [0, 0, 0];
    for (let i = 0; i < PLANE; i++) {
      for (let c = 0; c < 3; c++) {
        const v = d[i * 4 + c];
        const f = v / 255;
        pixels[c * PLANE + i] = (f - this.mean[c]) / this.std[c];
        sum[c] += f;
        sq[c] += f * f;
        hist[c][v >> 3]++;
      }
    }
    const mean = sum.map((s) => s / PLANE) as [number, number, number];
    const std = sq.map((s, c) => Math.sqrt(Math.max(s / PLANE - mean[c] * mean[c], 0))) as [number, number, number];
    return { pixels, image, stats: { mean, std, hist }, region };
  }
}

/**
 * Occlusion sensitivity: copies of the crop with one grid cell greyed out
 * each. Comparing their predictions with the original shows which regions
 * the decision depends on.
 */
export function occlusionBatch(pixels: Float32Array, size: number, grey: [number, number, number], grid: number, cells: number[]): Float32Array {
  const PLANE = size * size;
  const per = 3 * PLANE;
  const out = new Float32Array(cells.length * per);
  const cell = size / grid;
  cells.forEach((k, n) => {
    const off = n * per;
    out.set(pixels, off);
    const gx = k % grid, gy = Math.floor(k / grid);
    const x0 = Math.round(gx * cell), x1 = Math.round((gx + 1) * cell);
    const y0 = Math.round(gy * cell), y1 = Math.round((gy + 1) * cell);
    for (let c = 0; c < 3; c++)
      for (let y = y0; y < y1; y++) out.fill(grey[c], off + c * PLANE + y * size + x0, off + c * PLANE + y * size + x1);
  });
  return out;
}

/** Mirror a CHW tensor left–right (training-time augmentation). */
export function flipTensor(pixels: Float32Array, size: number): Float32Array {
  const out = new Float32Array(pixels.length);
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < size; y++) {
      const row = c * size * size + y * size;
      for (let x = 0; x < size; x++) out[row + x] = pixels[row + size - 1 - x];
    }
  return out;
}
