"""Ankahi ASR: Whisper / IndicWhisper with real n-best hypotheses.

    from ankahi.asr import transcribe
    res = transcribe(audio_16k_mono_f32, "hi", n_best=5)

Public entry point (AGENTS.md section 4): transcribe(audio, lang, user_id=None, n_best=5).
"""

from __future__ import annotations

import numpy as np

from ankahi.asr import adapters, models
from ankahi.asr.nbest import check_audio, decode_nbest
from ankahi.timing import timed
from ankahi.types import ASRResult, Hypothesis

LANGS = ("hi", "en", "ta")

__all__ = ["transcribe", "models", "adapters"]


def transcribe(
    audio: np.ndarray,
    lang: str,
    user_id: str | None = None,
    n_best: int = 5,
    *,
    model: str | None = None,
    num_beams: int | None = None,
) -> ASRResult:
    """Transcribe <=30 s of 16 kHz mono float32 audio into an n-best list.

    `model` (registry key or HF id, e.g. "large-v3") overrides the per-language
    default; meant for benchmarking. `user_id` selects the user's LoRA adapter from
    `data/adapters/<user_id>/` when its meta.json says `use_adapter` (validation WER
    not worse than base) and it was trained on the selected base model; otherwise the
    base model is used. `adapter_id` reports which adapter decoded (None = base).
    Model loading happens outside the timed "asr" block and is tracked in
    `models.STATS.load_ms`.
    """
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {LANGS}, got {lang!r}")
    audio = check_audio(audio)
    spec = models.resolve(lang, model)
    loaded = models.get(spec)
    path = adapters.resolve(user_id, spec.model_id)
    with adapters.infer_lock:
        adapter_id = adapters.activate(loaded, user_id, path)
        with timed("asr") as t:
            pairs = decode_nbest(loaded.model, loaded.processor, audio, lang, n_best=n_best, num_beams=num_beams)
    hyps = [Hypothesis(text=text, score=round(score, 4), rank=i) for i, (text, score) in enumerate(pairs)]
    return ASRResult(lang=lang, hypotheses=hyps, model_id=spec.model_id, adapter_id=adapter_id, timing=t.timing)
