// Visual voice-activity detection: MediaPipe Face Landmarker (self-hosted under /mediapipe/) on
// the webcam, mouth ratio + lip motion via vad-core. Video never leaves the browser.
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { VadCore, activity, type VadState } from "./vad-core";

export type { VadState };

let core = new VadCore();
let video: HTMLVideoElement | null = null;
let stream: MediaStream | null = null;
let landmarker: FaceLandmarker | null = null;
let running = false;
let enabled = true;
let frames: { t: number; active: boolean }[] = [];
let recording = false;

/** Current visual state. "off" = camera not running or lip check disabled. */
export function getVisualVadState(): VadState {
  return running && enabled ? core.state : "off";
}
export const cameraActive = () => running;
export function setLipCheck(on: boolean) { enabled = on; }

export async function cameraAvailable(): Promise<boolean> {
  try { return !!(await navigator.mediaDevices.enumerateDevices()).find((d) => d.kind === "videoinput"); } catch { return false; }
}

/** Attach an already-granted video stream and start detection. */
export async function startVad(s: MediaStream): Promise<boolean> {
  if (running) return true;
  try {
    if (!landmarker) {
      const fs = await FilesetResolver.forVisionTasks("/mediapipe");
      landmarker = await FaceLandmarker.createFromOptions(fs, {
        baseOptions: { modelAssetPath: "/mediapipe/face_landmarker.task", delegate: "CPU" },
        runningMode: "VIDEO", numFaces: 1,
      });
    }
    stream = s;
    video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.srcObject = s;
    await video.play();
    core = new VadCore();
    running = true;
    loop();
    return true;
  } catch { stopVad(); return false; }
}

/** The live camera stream (video-only) while lip check runs, for the short clip sent with each take. */
export function videoStream(): MediaStream | null { return running ? stream : null; }

export function stopVad() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null; video = null;
}

let lastVideoTime = -1, lastTs = 0;
function loop() {
  if (!running || !video || !landmarker) return;
  const v = video;
  if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
    lastVideoTime = v.currentTime;
    const ts = Math.max(performance.now(), lastTs + 1); lastTs = ts;
    let lm = null;
    try { lm = landmarker.detectForVideo(v, ts).faceLandmarks[0] ?? null; } catch { /* treat as no face */ }
    (window as unknown as { __lm: unknown }).__lm = lm ? [13, 14, 78, 308, 10, 152].map((i) => [lm![i].x, lm![i].y]) : null;
    const st = core.push(ts, lm);
    if (recording) frames.push({ t: ts, active: st === "speaking" });
  }
  if ("requestVideoFrameCallback" in v) (v as HTMLVideoElement).requestVideoFrameCallback(loop);
  else requestAnimationFrame(loop);
}

/** Begin / end collecting per-frame lip activity for one hold-to-talk. */
export function beginActivity(): number { frames = []; recording = true; return performance.now(); }
export function endActivity() { recording = false; return activity(frames); }

/** Debug/test hook: live signal values. */
(window as unknown as { __vad: () => unknown }).__vad = () => ({ state: core.state, ratio: core.ratio, motion: core.motion, openT: core.openT, calibrated: core.calibrated });
