// Pure framing logic for the recording page (no DOM, no MediaPipe) so it can be unit-tested.
// Landmarks are the 478 FaceLandmarker points, normalised 0..1 in the video frame.
// The face oval drawn on the preview is the target; the mouth box is the live mouth bounds.

export type Pt = { x: number; y: number };
export type FrameStatus = "loading" | "unavailable" | "no_face" | "dark" | "closer" | "back" | "centre" | "mouth" | "ok";

export const MESSAGES: Record<FrameStatus, string> = {
  loading: "Starting the camera check…",
  unavailable: "",
  no_face: "No face found: look at the camera",
  dark: "Face too dark: add some light",
  closer: "Move closer",
  back: "Move back a little",
  centre: "Centre your face",
  mouth: "Show your whole mouth",
  ok: "Lips clearly visible ✓",
};

export const FACE_MIN_H = 0.3;   // face height (fraction of frame) below this = too far
export const FACE_MAX_H = 0.92;  // above this = too close
export const CENTRE_DX = 0.2;
export const CENTRE_DY = 0.22;
export const MOUTH_MIN_W = 0.07; // mouth width (fraction of frame) below this = lips too small to see
export const MOUTH_EDGE = 0.02;  // mouth box must stay this far inside the frame
export const DARK_LUMA = 0.2;    // mean luma (0..1) of the face region below this = too dark

export interface Box { x0: number; y0: number; x1: number; y1: number }
export interface Assessment { status: FrameStatus; face: Box | null; mouth: Box | null; mouthInside: boolean }

const MOUTH_PTS = [61, 291, 0, 17, 13, 14, 78, 308, 37, 267, 84, 314];

export function bounds(lm: Pt[], idx?: number[]): Box {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  const pts = idx ? idx.map((i) => lm[i]) : lm;
  for (const p of pts) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  return { x0, y0, x1, y1 };
}

export function insideFrame(b: Box, m = MOUTH_EDGE): boolean {
  return b.x0 >= m && b.y0 >= m && b.x1 <= 1 - m && b.y1 <= 1 - m;
}

/** lm null = no face. luma = mean brightness (0..1) of the face region, or null if unknown. */
export function assess(lm: Pt[] | null, luma: number | null): Assessment {
  if (!lm) return { status: "no_face", face: null, mouth: null, mouthInside: false };
  const face = bounds(lm);
  const m = bounds(lm, MOUTH_PTS);
  const padX = (m.x1 - m.x0) * 0.15, padY = Math.max((m.y1 - m.y0) * 0.4, 0.01);
  const mouth = { x0: m.x0 - padX, y0: m.y0 - padY, x1: m.x1 + padX, y1: m.y1 + padY };
  const mouthInside = insideFrame(mouth);
  const h = face.y1 - face.y0;
  const cx = (face.x0 + face.x1) / 2, cy = (face.y0 + face.y1) / 2;
  let status: FrameStatus = "ok";
  if (luma !== null && luma < DARK_LUMA) status = "dark";
  else if (h < FACE_MIN_H || m.x1 - m.x0 < MOUTH_MIN_W) status = "closer";
  else if (h > FACE_MAX_H) status = "back";
  else if (Math.abs(cx - 0.5) > CENTRE_DX || Math.abs(cy - 0.5) > CENTRE_DY) status = "centre";
  else if (!mouthInside) status = "mouth";
  return { status, face, mouth, mouthInside };
}

/** Per-take "face in frame" ratio: share of frames with a face whose mouth box was inside the frame. */
export class InFrameMeter {
  private n = 0;
  private good = 0;
  reset() { this.n = 0; this.good = 0; }
  push(a: Assessment) { this.n++; if (a.face && a.mouthInside) this.good++; }
  get ratio(): number | null { return this.n ? Math.round((this.good / this.n) * 1000) / 1000 : null; }
}
