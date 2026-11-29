"""Audio-quality / visual-reliability estimates and reliability-weighted score fusion.

    fused = (1 - w_v) * z_audio + w_v * z_visual          (z = z-score over the bank's phrases)
    w_v   = w_max * sigmoid(slope * (q0 - q_a)) * clip(r_v / R_FULL, 0, 1)

q_a in [0, 1] = audio quality: mean of the available normalised cues
    snr     : clip((peak_db - floor_db - 10) / 30)   (20 ms frame levels, 95th - 10th percentile)
    voicing : clip(voiced_frac / 0.6)                (normalised autocorrelation > 0.5 at 60-400 Hz,
                                                       over speech frames; whisper ~ 0)
    asr     : clip(avg_logprob + 1) * (1 - no_speech_prob)   (only when ASR scores are passed in)
r_v in [0, 1] = visual reliability: fraction of video frames with the mouth inside the frame
(Auto-AVSR worker stat `mouth_in_frame_rate`; falls back to the face `detect_rate`).
The normalisers are fixed by hand; only (w_max, slope, q0) and the per-modality scorer are tuned
(scripts/match_pilot.py / match_eval.py, cross-condition CV). slope >= 0 => w_v never increases
with audio quality.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

R_FULL = 0.5  # mouth visible in >= 50 % of frames counts as fully reliable video


@dataclass
class FusionParams:
    w_max: float = 0.5
    slope: float = 8.0
    q0: float = 0.5
    audio_scorer: str = "dtw"  # "mean" | "dtw" | "both" (average of the two z-scores)
    visual_scorer: str = "dtw"

    def to_dict(self) -> dict:
        return asdict(self)


def visual_weight(q_a: float, r_v: float, p: FusionParams) -> float:
    if r_v is None or r_v <= 0:
        return 0.0
    g = 1.0 / (1.0 + math.exp(-p.slope * (p.q0 - q_a)))
    return float(p.w_max * g * min(1.0, max(0.0, r_v / R_FULL)))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return np.zeros_like(x)
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def modality_z(scores: dict[str, np.ndarray], scorer: str) -> np.ndarray | None:
    """scores: {"mean": per-phrase raw, "dtw": per-phrase raw}; returns the z-scored modality score."""
    if not scores:
        return None
    if scorer == "both":
        return 0.5 * (zscore(scores["mean"]) + zscore(scores["dtw"]))
    return zscore(scores[scorer])


def fuse(audio: dict | None, visual: dict | None, q_a: float, r_v: float, p: FusionParams
         ) -> tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None]:
    """Returns (fused, w_v, z_audio, z_visual)."""
    za = modality_z(audio, p.audio_scorer) if audio else None
    zv = modality_z(visual, p.visual_scorer) if visual else None
    if za is None and zv is None:
        raise ValueError("no modality to score")
    if zv is None:
        return za, 0.0, za, None
    if za is None:
        return zv, 1.0, None, zv
    w = visual_weight(q_a, r_v, p)
    return (1.0 - w) * za + w * zv, w, za, zv


# ---------------------------------------------------------------- audio quality
def _frame_db(audio: np.ndarray, frame: int) -> np.ndarray:
    n = audio.size // frame
    x = audio[: n * frame].reshape(n, frame).astype(np.float64)
    return 20 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-10)


def voiced_fraction(audio: np.ndarray, sr: int = 16000) -> float:
    """Fraction of speech frames (40 ms) whose normalised autocorrelation peak at 60-400 Hz exceeds 0.5."""
    frame = int(0.04 * sr)
    n = audio.size // frame
    if n < 3:
        return 0.0
    x = audio[: n * frame].reshape(n, frame).astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    db = 20 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-10)
    speech = db > max(np.percentile(db, 95) - 25, np.percentile(db, 10) + 6)
    if speech.sum() == 0:
        return 0.0
    x = x[speech]
    f = np.fft.rfft(x, 2 * frame, axis=1)
    ac = np.fft.irfft(np.abs(f) ** 2, axis=1)[:, :frame]
    ac = ac / (ac[:, :1] + 1e-10)
    lo, hi = int(sr / 400), int(sr / 60)
    return float((ac[:, lo:hi].max(axis=1) > 0.5).mean())


def audio_quality(audio: np.ndarray, sr: int = 16000, asr_logprob: float | None = None,
                  no_speech_prob: float | None = None) -> dict:
    db = _frame_db(np.asarray(audio, dtype=np.float32), int(0.02 * sr))
    snr = float(np.percentile(db, 95) - np.percentile(db, 10)) if db.size >= 5 else 0.0
    vf = voiced_fraction(audio, sr)
    cues = {"snr": float(np.clip((snr - 10) / 30, 0, 1)), "voicing": float(np.clip(vf / 0.6, 0, 1))}
    if asr_logprob is not None:
        cues["asr"] = float(np.clip(asr_logprob + 1.0, 0, 1) * (1.0 - (no_speech_prob or 0.0)))
    return {"q_a": float(np.mean(list(cues.values()))), "snr_db": round(snr, 2), "voiced_frac": round(vf, 3),
            "cues": cues}
