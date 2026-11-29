// Live face/lip framing guide for the recording page: draws a face oval + mouth box over the camera
// preview and reports whether the lips are clearly visible. Uses the same self-hosted MediaPipe
// Face Landmarker files as the visual VAD (web/public/mediapipe), with its own instance so the
// recorder never touches the VAD's camera. Video never leaves the browser except as the recorded take.
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { assess, InFrameMeter, MESSAGES, type Assessment, type FrameStatus } from "./framing-core";

const OK_HOLD_MS = 500;   // "ok" must hold this long before a take may start
const STEP_MS = 100;      // ~10 detections per second is plenty for framing

export class FramingGuide {
  status: FrameStatus = "loading";
  private video: HTMLVideoElement;
  private canvas: HTMLCanvasElement;
  private lm: FaceLandmarker | null = null;
  private loading: Promise<boolean> | null = null;
  private timer = 0;
  private okSince = 0;
  private last: Assessment | null = null;
  private meter = new InFrameMeter();
  private metering = false;
  private probe = document.createElement("canvas");
  onChange: (s: FrameStatus, msg: string) => void = () => {};

  constructor(video: HTMLVideoElement, canvas: HTMLCanvasElement) {
    this.video = video; this.canvas = canvas;
    this.probe.width = 32; this.probe.height = 24;
  }

  /** False when the model could not load: callers must then not block on the guide. */
  get available(): boolean { return this.status !== "unavailable"; }
  get message(): string { return MESSAGES[this.status]; }
  /** Face found, mouth in frame, sustained for half a second. */
  get ok(): boolean { return this.status === "ok" && performance.now() - this.okSince >= OK_HOLD_MS; }

  async start(): Promise<void> {
    if (this.timer) return;
    this.set("loading");
    if (!this.lm) {
      this.loading ??= (async () => {
        try {
          const fs = await FilesetResolver.forVisionTasks("/mediapipe");
          this.lm = await FaceLandmarker.createFromOptions(fs, {
            baseOptions: { modelAssetPath: "/mediapipe/face_landmarker.task", delegate: "CPU" },
            runningMode: "VIDEO", numFaces: 1,
          });
          return true;
        } catch { return false; }
      })();
      if (!(await this.loading)) { this.loading = null; this.set("unavailable"); return; }
    }
    this.timer = window.setInterval(() => this.step(), STEP_MS);
  }

  stop(): void {
    clearInterval(this.timer); this.timer = 0;
    this.canvas.getContext("2d")?.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.status !== "unavailable") this.set("loading");
  }

  beginTake(): void { this.meter.reset(); this.metering = true; }
  /** Fraction of the take's frames with the face found and the mouth inside the frame (null = no data). */
  endTake(): number | null { this.metering = false; return this.meter.ratio; }

  private set(s: FrameStatus): void {
    if (s === "ok" && this.status !== "ok") this.okSince = performance.now();
    if (s !== "ok") this.okSince = 0;
    if (s !== this.status) { this.status = s; this.onChange(s, MESSAGES[s]); }
  }

  private luma(face: { x0: number; y0: number; x1: number; y1: number }): number | null {
    const v = this.video;
    if (!v.videoWidth) return null;
    try {
      const c = this.probe.getContext("2d", { willReadFrequently: true })!;
      const sx = Math.max(0, face.x0) * v.videoWidth, sy = Math.max(0, face.y0) * v.videoHeight;
      const sw = Math.max(8, (Math.min(1, face.x1) - Math.max(0, face.x0)) * v.videoWidth);
      const sh = Math.max(8, (Math.min(1, face.y1) - Math.max(0, face.y0)) * v.videoHeight);
      c.drawImage(v, sx, sy, sw, sh, 0, 0, 32, 24);
      const d = c.getImageData(0, 0, 32, 24).data;
      let sum = 0;
      for (let i = 0; i < d.length; i += 4) sum += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
      return sum / (d.length / 4) / 255;
    } catch { return null; }
  }

  private step(): void {
    const v = this.video;
    if (!this.lm || v.readyState < 2 || !v.videoWidth) return;
    let lm = null;
    try { lm = this.lm.detectForVideo(v, performance.now()).faceLandmarks[0] ?? null; } catch { /* treat as no face */ }
    const first = lm ? assess(lm, null) : null;
    const a = lm && first?.face ? assess(lm, this.luma(first.face)) : assess(null, null);
    this.last = a;
    if (this.metering) this.meter.push(a);
    this.set(a.status);
    this.draw(a);
  }

  private draw(a: Assessment): void {
    const c = this.canvas;
    if (c.width !== c.clientWidth || c.height !== c.clientHeight) { c.width = c.clientWidth || 280; c.height = c.clientHeight || 210; }
    const g = c.getContext("2d");
    if (!g) return;
    const W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const good = a.status === "ok";
    g.lineWidth = 3;
    g.strokeStyle = good ? "#2e9d4f" : "#e0a000";
    g.setLineDash([8, 6]);
    g.beginPath();
    g.ellipse(W / 2, H / 2, W * 0.22, H * 0.4, 0, 0, Math.PI * 2); // target face oval
    g.stroke();
    if (a.mouth) {
      g.setLineDash([]);
      g.strokeStyle = a.mouthInside ? "#2e9d4f" : "#b00020";
      g.strokeRect(a.mouth.x0 * W, a.mouth.y0 * H, (a.mouth.x1 - a.mouth.x0) * W, (a.mouth.y1 - a.mouth.y0) * H);
    }
  }
}
