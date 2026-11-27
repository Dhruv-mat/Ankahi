// Visual VAD hook. STUB owned by the vision-engineer, who will replace it with MediaPipe Face
// Landmarker (mouth aspect ratio + lip-motion energy). Keep the exported signature stable:
// main.ts asks this on every recorder chunk and skips uploading recordings where the user's
// lips never moved.

export type VadState = "speaking" | "silent" | "no_face";

/** Current visual voice-activity state. Stub: always "speaking". */
export function getVisualVadState(): VadState {
  return "speaking";
}
