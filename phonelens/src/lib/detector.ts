import { ObjectDetector } from '@mediapipe/tasks-vision';
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url';
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url';
import type { Detection } from './types';

/**
 * EfficientDet-Lite0 trained on COCO (80 classes, one of which is "cell phone"),
 * self-hosted copy of Google's MediaPipe model (Apache-2.0).
 */
export const DETECTOR_MODEL = `${import.meta.env.BASE_URL}models/detector/efficientdet_lite0.tflite`;

/**
 * COCO labels we accept as "a phone", with a weight. Phones held up to a
 * camera are very often labelled "remote" by COCO detectors, so it counts too
 * (the zero-shot gates downstream double-check).
 */
export const PHONE_LABELS: Record<string, number> = { 'cell phone': 1, remote: 0.75 };
export const isPhoneLabel = (label: string) => label in PHONE_LABELS;

type Delegate = 'GPU' | 'CPU';

export class Detector {
  private od: ObjectDetector | null = null;
  delegate: Delegate = 'GPU';
  private lastTs = 0;

  get ready() {
    return this.od !== null;
  }

  private create(delegate: Delegate) {
    return ObjectDetector.createFromOptions(
      { wasmLoaderPath, wasmBinaryPath },
      {
        baseOptions: { modelAssetPath: DETECTOR_MODEL, delegate },
        runningMode: 'VIDEO',
        scoreThreshold: 0.15,
        maxResults: 10,
      },
    );
  }

  /** Average latency of a few passes over a test image. */
  private bench(od: ObjectDetector) {
    const c = document.createElement('canvas');
    c.width = 640;
    c.height = 480;
    const g = c.getContext('2d')!;
    g.fillStyle = '#ddd';
    g.fillRect(0, 0, 640, 480);
    od.detectForVideo(c, (this.lastTs += 10)); // first call includes setup
    const t0 = performance.now();
    for (let i = 0; i < 2; i++) od.detectForVideo(c, (this.lastTs += 10));
    return (performance.now() - t0) / 2;
  }

  /**
   * Prefers the GPU delegate, but some devices (and headless browsers) only
   * have a software GPU, so if it's slow we compare it with the CPU path.
   */
  async init(prefer: Delegate | null = null) {
    const order: Delegate[] = prefer === 'CPU' ? ['CPU'] : ['GPU', 'CPU'];
    let lastError: unknown;
    for (const delegate of order) {
      try {
        const od = await this.create(delegate);
        const ms = this.bench(od);
        if (delegate === 'GPU' && ms > 90 && !prefer) {
          try {
            const cpu = await this.create('CPU');
            if (this.bench(cpu) < ms) {
              od.close();
              this.od = cpu;
              this.delegate = 'CPU';
              return;
            }
            cpu.close();
          } catch {
            /* keep the GPU one */
          }
        }
        this.od = od;
        this.delegate = delegate;
        return;
      } catch (e) {
        lastError = e;
      }
    }
    throw lastError;
  }

  /** Runs one detection pass. Boxes are returned normalised to the frame size. */
  detect(el: HTMLVideoElement | HTMLImageElement, width: number, height: number): { detections: Detection[]; ms: number } {
    if (!this.od) return { detections: [], ms: 0 };
    const ts = Math.max(performance.now(), this.lastTs + 1);
    this.lastTs = ts;
    const t0 = performance.now();
    const res = this.od.detectForVideo(el, ts);
    const ms = performance.now() - t0;
    const detections: Detection[] = res.detections
      .filter((d) => d.boundingBox && d.categories[0])
      .map((d) => {
        const b = d.boundingBox!;
        const c = d.categories[0];
        return {
          label: c.categoryName || c.displayName || `class ${c.index}`,
          score: c.score,
          box: { x: b.originX / width, y: b.originY / height, w: b.width / width, h: b.height / height },
        };
      });
    return { detections, ms };
  }
}
