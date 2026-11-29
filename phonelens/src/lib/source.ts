export type SourceKind = 'none' | 'camera' | 'image' | 'video';
export type Facing = 'environment' | 'user';

/** What the views read from a frame source: the local camera/file, or a shared phone's stream. */
export interface SourceView {
  readonly kind: SourceKind;
  readonly facing: Facing;
  readonly ready: boolean;
  /** Intrinsic size of `element` (what drawImage sees). */
  readonly width: number;
  readonly height: number;
  readonly element: HTMLVideoElement | HTMLImageElement;
  readonly mirrored: boolean;
  /** The camera's own resolution: on a watching screen, the phone's rather than the received stream's. */
  readonly frameSize: readonly [number, number];
}

/**
 * Where frames come from: the live camera (default), or a photo / video the
 * user picked — handy on a laptop without a second phone around.
 */
export class FrameSource implements SourceView {
  kind: SourceKind = 'none';
  facing: Facing = 'environment';
  label = '';
  private stream: MediaStream | null = null;
  private objectUrl: string | null = null;

  constructor(
    readonly video: HTMLVideoElement,
    readonly image: HTMLImageElement,
  ) {}

  get element(): HTMLVideoElement | HTMLImageElement {
    return this.kind === 'image' ? this.image : this.video;
  }

  get width() {
    return this.kind === 'image' ? this.image.naturalWidth : this.video.videoWidth;
  }

  get height() {
    return this.kind === 'image' ? this.image.naturalHeight : this.video.videoHeight;
  }

  get frameSize(): [number, number] {
    return [this.width, this.height];
  }

  /** The live camera track (null for files). */
  get track(): MediaStreamTrack | null {
    return this.stream?.getVideoTracks()[0] ?? null;
  }

  get ready() {
    if (this.kind === 'none') return false;
    if (this.kind === 'image') return this.image.complete && this.image.naturalWidth > 0;
    return this.video.readyState >= 2 && this.video.videoWidth > 0;
  }

  /** The front camera is shown mirrored, like a mirror. */
  get mirrored() {
    return this.kind === 'camera' && this.facing === 'user';
  }

  get nominalFps(): number | null {
    const t = this.stream?.getVideoTracks()[0];
    return t?.getSettings().frameRate ?? null;
  }

  static async cameraCount(): Promise<number> {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === 'videoinput').length;
    } catch {
      return 0;
    }
  }

  async startCamera(facing: Facing = this.facing) {
    if (!window.isSecureContext) {
      throw new Error('Camera access needs a secure page. Open the app over https:// (or on localhost).');
    }
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser cannot access the camera.');
    this.stop();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    const track = this.stream.getVideoTracks()[0];
    const actual = track.getSettings().facingMode;
    this.facing = actual === 'user' || actual === 'environment' ? actual : facing;
    this.label = track.label || 'Camera';
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.loop = false;
    this.kind = 'camera';
    await this.video.play();
  }

  async flip() {
    await this.startCamera(this.facing === 'environment' ? 'user' : 'environment');
  }

  async useFile(file: File) {
    this.stop();
    this.objectUrl = URL.createObjectURL(file);
    this.label = file.name;
    if (file.type.startsWith('video/')) {
      this.video.srcObject = null;
      this.video.src = this.objectUrl;
      this.video.muted = true;
      this.video.loop = true;
      this.kind = 'video';
      await this.video.play();
    } else {
      this.image.src = this.objectUrl;
      await this.image.decode();
      this.kind = 'image';
    }
  }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.objectUrl) URL.revokeObjectURL(this.objectUrl);
    this.objectUrl = null;
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.srcObject = null;
    this.kind = 'none';
  }
}
