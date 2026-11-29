"""Energy VAD used to trim leading/trailing non-speech before Whisper (no model, no new dependency).

Why: Whisper hallucinates ("uh-huh", "Thank you.", "you") on silence, breathing and noise, and the
SAP Challenge 2025 systems trim non-speech first. Mumbled / whispered / weak voices are LOW energy, so
the rule is relative to the clip's own noise floor and deliberately lenient:

    frame = 20 ms, level = RMS in dB
    floor = 10th percentile level, peak = 95th percentile level
    speech present  iff  peak - floor >= MIN_DYNAMIC_DB  and  peak >= ABS_MIN_DB
    speech frame    iff  level > max(floor + FLOOR_MARGIN_DB, peak - RANGE_DB, ABS_MIN_DB)
    runs of < MIN_RUN_FRAMES speech frames (clicks) are ignored, the span keeps PAD_S (1 s) on both sides

Only leading/trailing silence is removed; pauses inside the utterance are kept. Constants were
checked on train/dev material only (scripts/asr_guard_hallu.py, docs/asr-notes.md "Hallucination guard").
"""

from __future__ import annotations

import numpy as np

SR = 16000
FRAME = 320  # 20 ms
MIN_DYNAMIC_DB = 9.0
ABS_MIN_DB = -64.0  # ~6e-4 RMS: below this nothing is a voice
FLOOR_MARGIN_DB = 7.0
RANGE_DB = 35.0
MIN_RUN_FRAMES = 3  # 60 ms
MIN_SPEECH_FRAMES = 5  # 100 ms in total
PAD_S = 1.0  # Whisper wants margin: 0.3 s padding cost +2 pt WER on clean clips and +15 pt on repeated sentences (docs/asr-notes.md)


def frame_levels_db(audio: np.ndarray, frame: int = FRAME) -> np.ndarray:
    n = audio.size // frame
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    x = audio[: n * frame].reshape(n, frame).astype(np.float64)
    rms = np.sqrt((x * x).mean(axis=1))
    return (20.0 * np.log10(rms + 1e-10)).astype(np.float32)


def speech_span(audio: np.ndarray, sr: int = SR) -> tuple[float, float] | None:
    """(start_s, end_s) of the speech region incl. padding, or None when the clip holds no speech."""
    assert sr == SR, "energy VAD is tuned for 16 kHz"
    lv = frame_levels_db(audio)
    if lv.size < MIN_SPEECH_FRAMES:
        return None
    floor, peak = float(np.percentile(lv, 10)), float(np.percentile(lv, 95))
    if peak < ABS_MIN_DB or peak - floor < MIN_DYNAMIC_DB:
        return None
    thr = max(floor + FLOOR_MARGIN_DB, peak - RANGE_DB, ABS_MIN_DB)
    active = lv > thr
    # keep only runs of >= MIN_RUN_FRAMES frames
    keep = np.zeros_like(active)
    i = 0
    while i < active.size:
        if active[i]:
            j = i
            while j < active.size and active[j]:
                j += 1
            if j - i >= MIN_RUN_FRAMES:
                keep[i:j] = True
            i = j
        else:
            i += 1
    if keep.sum() < MIN_SPEECH_FRAMES:
        return None
    idx = np.flatnonzero(keep)
    total = audio.size / sr
    start = max(0.0, idx[0] * FRAME / sr - PAD_S)
    end = min(total, (idx[-1] + 1) * FRAME / sr + PAD_S)
    return round(start, 3), round(end, 3)


def trim_nonspeech(audio: np.ndarray, sr: int = SR) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Return (trimmed_audio, (start_s, end_s)); (empty array, None) when no speech remains."""
    span = speech_span(audio, sr)
    if span is None:
        return audio[:0], None
    a, b = int(round(span[0] * sr)), int(round(span[1] * sr))
    return (audio if (a == 0 and b >= audio.size) else audio[a:b]), span
