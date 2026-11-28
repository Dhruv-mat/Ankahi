// Pure endpointing logic for the guided recording session (no DOM, no audio APIs).
// Works for whispers: thresholds are relative to the noise floor measured during the countdown.
// A Python reference with the same thresholds lives in tests/test_record.py.

export const SPEECH_MIN_S = 0.15; // speech must stay above the speech threshold this long
export const SILENCE_END_S = 1.0; // silence after speech that ends the take
export const MAX_TAKE_S = 8; // hard cap per take
export const PAD_S = 0.3; // kept before speech onset and after the last loud frame
export const FLOOR_WINDOW_S = 0.6; // noise floor is measured over this long

const gain = (db: number) => 10 ** (db / 20);

/** Noise floor from a window of per-frame RMS values (linear, 0..1). */
export function estimateFloor(rms: number[]): number {
  if (!rms.length) return 1e-4;
  // 30th percentile, not the mean: robust to the user starting to speak during "1".
  const sorted = [...rms].sort((a, b) => a - b);
  return Math.max(sorted[Math.floor(0.3 * (sorted.length - 1))], 1e-5);
}
/** Speech starts above floor + 6 dB (x2): whispers on a raw, no-auto-gain mic are often only ~6-10 dB over the room. */
export const speechThreshold = (floor: number) => floor * gain(6);
/** Speech is over below floor + 3.5 dB (x1.5). */
export const silenceThreshold = (floor: number) => floor * gain(3.5);

export type EpState = "waiting" | "speaking" | "done" | "timeout";

export class Endpointer {
  state: EpState = "waiting";
  t = 0; // seconds since the take started
  onsetT: number | null = null;
  lastLoudT = 0;
  private runStart: number | null = null;
  private runLen = 0;
  private silentFor = 0;
  readonly speechThr: number;
  readonly silenceThr: number;

  constructor(floor: number) {
    this.speechThr = speechThreshold(floor);
    this.silenceThr = silenceThreshold(floor);
  }

  /** Feed one frame (its RMS and duration in seconds). */
  push(rms: number, dt: number): EpState {
    if (this.state === "done" || this.state === "timeout") return this.state;
    this.t += dt;
    if (this.state === "waiting") {
      if (rms > this.speechThr) {
        if (this.runStart === null) this.runStart = this.t - dt;
        this.runLen += dt;
        if (this.runLen >= SPEECH_MIN_S) {
          this.state = "speaking";
          this.onsetT = this.runStart;
          this.lastLoudT = this.t;
          this.silentFor = 0;
        }
      } else {
        this.runStart = null;
        this.runLen = 0;
      }
    } else if (rms >= this.silenceThr) {
      this.silentFor = 0;
      this.lastLoudT = this.t;
    } else {
      this.silentFor += dt;
      if (this.silentFor >= SILENCE_END_S) this.state = "done";
    }
    if (this.t >= MAX_TAKE_S && this.state !== "done") this.state = this.onsetT === null ? "timeout" : "done";
    return this.state;
  }
}

/** Sample range to keep, given the take clock (s), the pre-roll length (s) and the sample rate. */
export function trimRange(ep: Endpointer, preRollS: number, totalSamples: number, sr: number): [number, number] {
  const onset = ep.onsetT ?? 0;
  const start = Math.max(0, Math.round((preRollS + onset - PAD_S) * sr));
  const end = Math.min(totalSamples, Math.round((preRollS + ep.lastLoudT + PAD_S) * sr));
  return [start, Math.max(start, end)];
}
