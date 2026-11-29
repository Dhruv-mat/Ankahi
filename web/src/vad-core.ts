// Pure visual-VAD logic (no DOM, no MediaPipe) so it can be unit-tested with synthetic landmarks.
// Constants: chosen by hand for a 640x480 @ ~30 fps webcam.
// Inner-lip gap / mouth width is ~0.00-0.03 with the mouth closed and ~0.06-0.4 while talking, so
// OPEN_T sits just above the resting jitter. Whispered or slurred speech opens the mouth little,
// so lip MOTION (smoothed |delta ratio|) is a second path to "speaking". Hangover bridges the
// short closures between words.

export const OPEN_T = 0.07;          // ratio above this = mouth open
export const MOTION_T = 0.010;       // smoothed |delta ratio| per frame above this = lips moving
export const OFF_FACTOR = 0.65;      // hysteresis: to stop, ratio < OPEN_T*f AND motion < MOTION_T*f
export const HANGOVER_MS = 250;      // keep "speaking" this long after the signals drop
export const MOTION_TAU_MS = 200;    // smoothing window for lip motion
export const CALIB_MS = 2000;        // resting-mouth calibration window at camera start
export const CALIB_MARGIN = 0.05;    // calibrated OPEN_T = resting median + margin, clamped below
export const OPEN_T_MIN = 0.05;
export const OPEN_T_MAX = 0.12;

export type VadState = "speaking" | "silent" | "no_face" | "off";
export type Pt = { x: number; y: number };

/** Mouth-opening ratio from the 478 FaceLandmarker points: |13-14| / |78-308|. */
export function mouthRatio(lm: Pt[]): number {
  const a = lm[13], b = lm[14], l = lm[78], r = lm[308];
  const w = Math.hypot(l.x - r.x, l.y - r.y);
  return w > 1e-6 ? Math.hypot(a.x - b.x, a.y - b.y) / w : 0;
}

export class VadCore {
  openT = OPEN_T;
  state: VadState = "silent";
  ratio = 0;
  motion = 0;
  calibrated = false;
  private prev: number | null = null;
  private lastT = 0;
  private speaking = false;
  private belowSince = 0;
  private calibStart = -1;
  private calib: number[] = [];

  /** Feed one frame. t in ms (monotonic). lm null = no face. Returns the new state. */
  push(t: number, lm: Pt[] | null): VadState {
    if (!lm) {
      this.prev = null; this.speaking = false; this.motion = 0;
      return (this.state = "no_face");
    }
    const ratio = mouthRatio(lm);
    this.ratio = ratio;
    if (!this.calibrated) {
      if (this.calibStart < 0) this.calibStart = t;
      this.calib.push(ratio);
      if (t - this.calibStart >= CALIB_MS) {
        const s = [...this.calib].sort((a, b) => a - b);
        const med = s[Math.floor(s.length / 2)];
        this.openT = Math.min(OPEN_T_MAX, Math.max(OPEN_T_MIN, med + CALIB_MARGIN));
        this.calibrated = true;
      }
    }
    const d = this.prev === null ? 0 : Math.abs(ratio - this.prev);
    const alpha = 1 - Math.exp(-Math.max(1, t - this.lastT) / MOTION_TAU_MS);
    this.motion = this.prev === null ? 0 : this.motion + alpha * (d - this.motion);
    this.prev = ratio; this.lastT = t;

    const on = ratio > this.openT || this.motion > MOTION_T;
    const off = ratio < this.openT * OFF_FACTOR && this.motion < MOTION_T * OFF_FACTOR;
    if (on) { this.speaking = true; this.belowSince = 0; }
    else if (this.speaking && off) {
      if (!this.belowSince) this.belowSince = t;
      if (t - this.belowSince >= HANGOVER_MS) { this.speaking = false; this.belowSince = 0; }
    } else if (this.speaking) this.belowSince = 0; // in the hysteresis band: stay on
    return (this.state = this.speaking ? "speaking" : "silent");
  }
}

/** Total lip-active time and span (ms) from per-frame samples. */
export function activity(frames: { t: number; active: boolean }[]) {
  let covered = 0, start = -1, end = -1;
  for (let i = 0; i < frames.length; i++) {
    if (!frames[i].active) continue;
    const next = i + 1 < frames.length ? frames[i + 1].t : frames[i].t + 33;
    covered += Math.min(200, next - frames[i].t);
    if (start < 0) start = frames[i].t;
    end = next;
  }
  return { covered, start, end };
}
