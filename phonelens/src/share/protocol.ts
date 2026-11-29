/**
 * Wire format between a phone that shares its scan (the host) and the screens
 * watching it (viewers).
 *
 * Video travels as a normal WebRTC video track. Everything else, i.e. the
 * scanner's events, goes over one reliable, ordered data channel per viewer:
 *
 *   message = [u32 header length][header: JSON][padding][binary parts…]
 *
 * Typed arrays in a message are moved out of the JSON into the binary parts
 * (float32 as is; the transformer's internals as float16, which halves them
 * with no visible difference). Messages are cut into 16 KB chunks, because
 * some browsers split or drop larger data-channel messages.
 */
import type { Introspection } from '../lib/model';
import type { Region } from '../lib/preprocess';
import type { Identification } from '../lib/scanner';
import type { GateReading } from '../lib/trainer';
import type { Facing, SourceKind } from '../lib/source';
import type { Box, ClassInfo, Detection, ScanState, ScoreResult } from '../lib/types';

export const PROTOCOL = 1;
export const MAX_VIEWERS = 4;

// ── pairing codes ─────────────────────────────────────────────────────────
/** No 0/O, 1/I/L: easy to read off a screen and type. */
const ALPHABET = '23456789ABCDEFGHJKMNPQRSTUVWXYZ';
export const CODE_LENGTH = 6;
const PEER_PREFIX = 'phonelens-v1-';

export function newCode(): string {
  let out = '';
  while (out.length < CODE_LENGTH)
    for (const b of crypto.getRandomValues(new Uint8Array(CODE_LENGTH * 2)))
      // 256 isn't a multiple of 31: skip the top values so every letter is equally likely
      if (b < 248 && out.length < CODE_LENGTH) out += ALPHABET[b % 31];
  return out;
}

/** "k7m-4qx", "K7M 4QX" → "K7M4QX"; null if it can't be a code. */
export function parseCode(input: string | null | undefined): string | null {
  const c = (input ?? '').toUpperCase().replace(/[\s-]/g, '');
  return c.length === CODE_LENGTH && [...c].every((ch) => ALPHABET.includes(ch)) ? c : null;
}

export const formatCode = (code: string) => `${code.slice(0, 3)}-${code.slice(3)}`;
export const peerIdFor = (code: string) => PEER_PREFIX + code;

/** The link a viewer opens: this page with ?watch=CODE. */
export function watchUrl(code: string): string {
  const u = new URL(location.href);
  u.search = '';
  u.hash = '';
  u.searchParams.set('watch', code);
  return u.href;
}

// ── messages ──────────────────────────────────────────────────────────────
export interface SourceInfo {
  kind: SourceKind;
  facing: Facing;
  mirrored: boolean;
  /** The phone's own frame size. */
  w: number;
  h: number;
  /** Bumped each time the phone starts a new source (camera, photo, video). */
  epoch: number;
}

export interface HostStatus {
  protocol: number;
  modelId: string;
  source: SourceInfo;
  mode: 'auto' | 'center';
  paused: boolean;
  state: ScanState;
  canFlip: boolean;
  detector: { status: 'loading' | 'ready' | 'error'; delegate: string | null };
  encoder: { status: 'loading' | 'ready' | 'error'; label: string; device: 'webgpu' | 'wasm' | null; threads: number };
  viewers: number;
}

export interface TrainedState {
  labels: ClassInfo[];
  heads: { label: string; w: Float32Array; b: number }[];
  shots: number;
}

export type HostMsg =
  | { type: 'status'; status: HostStatus }
  | { type: 'detect'; ms: number; hz: number; detections: Detection[]; target: Detection | null; tracked: Box | null; region: Region | null }
  | { type: 'crop'; jpeg: Uint8Array; stats: { mean: [number, number, number]; std: [number, number, number] }; region: Region }
  | { type: 'encodeStart'; kind: 'live' | 'evidence' | 'capture'; batch: number }
  | {
      type: 'score';
      ms: number;
      state: ScanState;
      id: Identification | null;
      drift: number | null;
      trained: GateReading[];
      result: ScoreResult;
      intro: Introspection | null;
      region: Region | null;
    }
  | {
      type: 'evidence';
      /** Which occlusion run this belongs to; the crop image is sent once per run. */
      job: number;
      jpeg?: Uint8Array;
      ms: number;
      grid: number;
      deltas: Float32Array;
      label: string;
      unit: 'log P' | 'logit';
      done: number;
      passes: number;
    }
  | { type: 'state'; state: ScanState }
  | { type: 'reset' }
  | { type: 'trained'; trained: TrainedState }
  | { type: 'bye'; reason: 'stopped' | 'removed' | 'full' };

export type ControlAction = 'pause' | 'resume' | 'mode' | 'flip';
export const CONTROL_ACTIONS: readonly ControlAction[] = ['pause', 'resume', 'mode', 'flip'];
export type ViewerMsg = { type: 'control'; action: ControlAction };

/** Messages a slow viewer can skip: the next one replaces them. */
export const DROPPABLE = new Set<HostMsg['type']>(['detect', 'crop', 'score', 'encodeStart', 'evidence']);

// ── float16 ───────────────────────────────────────────────────────────────
/** Marks a Float32Array to travel as float16. */
export class Half {
  constructor(readonly a: Float32Array) {}
}
export const half = (a: Float32Array) => new Half(a);

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
function toHalfBits(v: number): number {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const e32 = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (e32 === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0); // inf / NaN
  let exp = e32 - 127 + 15;
  if (exp <= 0) {
    if (exp < -10) return sign; // too small: ±0
    mant = (mant | 0x800000) >> (1 - exp);
    return sign | ((mant + 0x1000) >> 13); // subnormal (a carry correctly becomes the smallest normal)
  }
  mant += 0x1000; // round to nearest
  if (mant & 0x800000) {
    mant = 0;
    exp++;
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >> 13);
}

let halfTable: Float32Array | null = null;
function fromHalf(bits: Uint16Array): Float32Array {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
      halfTable[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
  }
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = halfTable[bits[i]];
  return out;
}

// ── pack / unpack ─────────────────────────────────────────────────────────
type PartType = 'f32' | 'f16' | 'u8' | 'u32' | 'i32';
interface PartRef {
  $b: number;
  t: PartType;
  o: number;
  n: number;
}
const align4 = (n: number) => (n + 3) & ~3;

export function pack(msg: HostMsg | ViewerMsg): Uint8Array {
  const parts: Uint8Array[] = [];
  let offset = 0;
  const part = (view: ArrayBufferView, t: PartType): PartRef => {
    const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
    const ref = { $b: parts.length, t, o: offset, n: bytes.byteLength };
    parts.push(bytes);
    offset = align4(offset + bytes.byteLength);
    return ref;
  };
  const header = JSON.stringify(msg, (_key, v: unknown) => {
    if (v instanceof Half) {
      const bits = new Uint16Array(v.a.length);
      for (let i = 0; i < bits.length; i++) bits[i] = toHalfBits(v.a[i]);
      return part(bits, 'f16');
    }
    if (v instanceof Float32Array) return part(v, 'f32');
    if (v instanceof Uint8Array) return part(v, 'u8');
    if (v instanceof Uint32Array) return part(v, 'u32');
    if (v instanceof Int32Array) return part(v, 'i32');
    return v;
  });
  const head = new TextEncoder().encode(header);
  const start = align4(4 + head.byteLength);
  const out = new Uint8Array(start + offset);
  new DataView(out.buffer).setUint32(0, head.byteLength, true);
  out.set(head, 4);
  let o = start;
  for (const p of parts) {
    out.set(p, o);
    o = align4(o + p.byteLength);
  }
  return out;
}

/**
 * Text that came from another device is shown in the page, sometimes as HTML.
 * Characters that could open a tag, an entity or leave an attribute are
 * swapped for look-alikes, so a hostile peer can't inject markup.
 */
const SAFE: Record<string, string> = { '<': '‹', '>': '›', '&': '＆', '"': '”', "'": '’', '`': 'ˋ' };
export const defang = (s: string) => s.replace(/[<>&"'`]/g, (c) => SAFE[c]);

export function unpack<T = HostMsg | ViewerMsg>(buf: ArrayBuffer): T {
  const view = new DataView(buf);
  const len = view.getUint32(0, true);
  if (len > buf.byteLength - 4) throw new Error('truncated message');
  const start = align4(4 + len);
  const header = new TextDecoder().decode(new Uint8Array(buf, 4, len));
  return JSON.parse(header, (_key, v: unknown) => {
    if (typeof v === 'string') return defang(v);
    if (v && typeof v === 'object' && typeof (v as PartRef).$b === 'number') {
      const { t, o, n } = v as PartRef;
      if (start + o + n > buf.byteLength) throw new Error('bad part');
      const at = start + o;
      switch (t) {
        case 'f32':
          return new Float32Array(buf.slice(at, at + n));
        case 'f16':
          return fromHalf(new Uint16Array(buf.slice(at, at + n)));
        case 'u8':
          return new Uint8Array(buf.slice(at, at + n));
        case 'u32':
          return new Uint32Array(buf.slice(at, at + n));
        case 'i32':
          return new Int32Array(buf.slice(at, at + n));
      }
      throw new Error('bad part type');
    }
    return v;
  }) as T;
}

// ── chunking ──────────────────────────────────────────────────────────────
const CHUNK = 16 * 1024 - 64;
const LAST = 1;

/** Splits a packed message into data-channel-sized pieces: [flags][bytes]. */
export function chunk(msg: Uint8Array): ArrayBuffer[] {
  const out: ArrayBuffer[] = [];
  for (let i = 0; i < msg.byteLength || i === 0; i += CHUNK) {
    const end = Math.min(msg.byteLength, i + CHUNK);
    const c = new Uint8Array(1 + end - i);
    c[0] = end === msg.byteLength ? LAST : 0;
    c.set(msg.subarray(i, end), 1);
    out.push(c.buffer);
    if (end === msg.byteLength) break;
  }
  return out;
}

/** Joins chunks back into messages (the channel is reliable and ordered). */
export class Reassembler {
  private pieces: Uint8Array[] = [];
  private size = 0;
  /** Cap, so a misbehaving peer can't make us buffer without end. */
  constructor(private max = 8 * 1024 * 1024) {}

  push(data: ArrayBuffer): ArrayBuffer | null {
    const c = new Uint8Array(data);
    if (!c.byteLength) return null;
    this.pieces.push(c.subarray(1));
    this.size += c.byteLength - 1;
    if (this.size > this.max) {
      this.pieces = [];
      this.size = 0;
      throw new Error('message too large');
    }
    if (!(c[0] & LAST)) return null;
    const out = new Uint8Array(this.size);
    let o = 0;
    for (const p of this.pieces) {
      out.set(p, o);
      o += p.byteLength;
    }
    this.pieces = [];
    this.size = 0;
    return out.buffer;
  }
}

// ── images ────────────────────────────────────────────────────────────────
let jpegCanvas: HTMLCanvasElement | null = null;
/** ImageData → JPEG bytes (the crops are 256², ≈ 15–25 KB at this quality). */
export async function encodeJpeg(image: ImageData, quality = 0.82): Promise<Uint8Array> {
  const c = (jpegCanvas ??= document.createElement('canvas'));
  c.width = image.width;
  c.height = image.height;
  c.getContext('2d')!.putImageData(image, 0, 0);
  const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', quality));
  if (!blob) throw new Error('JPEG encoding failed');
  return new Uint8Array(await blob.arrayBuffer());
}

let decodeCtx: CanvasRenderingContext2D | null = null;
/** JPEG bytes → ImageData of the given size. */
export async function decodeJpeg(bytes: Uint8Array, size: number): Promise<ImageData> {
  const bmp = await createImageBitmap(new Blob([bytes as BlobPart], { type: 'image/jpeg' }));
  if (!decodeCtx) decodeCtx = document.createElement('canvas').getContext('2d', { willReadFrequently: true })!;
  const c = decodeCtx.canvas;
  if (c.width !== size || c.height !== size) c.width = c.height = size;
  decodeCtx.drawImage(bmp, 0, 0, size, size);
  bmp.close();
  return decodeCtx.getImageData(0, 0, size, size);
}
