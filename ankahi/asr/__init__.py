"""Ankahi ASR: Whisper / IndicWhisper with real n-best hypotheses and a hallucination guard.

    from ankahi.asr import transcribe
    res = transcribe(audio_16k_mono_f32, "hi", n_best=5, vocab=["Meera"], context="last sentence")

Public entry point (AGENTS.md section 4): transcribe(audio, lang, user_id=None, n_best=5).
Guard (docs/asr-notes.md "Hallucination guard"): VAD trim -> biased n-best decode -> Whisper reliability rules
and filler suppression. Nothing intelligible -> ASRResult(no_speech=True) with one empty sentinel hypothesis.
"""

from __future__ import annotations

import numpy as np

from ankahi.asr import adapters, guard, models
from ankahi.asr import vad as vad_mod
from ankahi.asr.nbest import check_audio, decode_nbest_ex
from ankahi.asr.vad import trim_nonspeech
from ankahi.timing import timed
from ankahi.types import ASRResult, Hypothesis, Timing

LANGS = ("hi", "en", "ta")

__all__ = ["transcribe", "screen", "models", "adapters", "guard"]


def _sentinel(lang: str, model_id: str, adapter_id, timing: Timing, reason: str, **kw) -> ASRResult:
    """Nothing intelligible: one empty hypothesis (keeps `hypotheses[0]` valid) + no_speech/unreliable flags."""
    return ASRResult(
        lang=lang, hypotheses=[Hypothesis(text="", score=guard.SENTINEL_SCORE, rank=0)], model_id=model_id,
        adapter_id=adapter_id, timing=timing, no_speech=True, reliable=False, reject_reason=reason, **kw,
    )


def screen(raw, lang: str, no_speech_prob: float | None, policy: guard.Policy) -> tuple[list, str | None]:
    """Apply filler suppression + Whisper reliability rules to decoded `RawHyp`s.

    Returns (survivors in score order, reason the model's own top-1 was rejected or None)."""
    kept, top_reason = [], None
    for i, h in enumerate(raw):
        kind = guard.filler_kind(h.text, lang)
        why = None
        if kind in ("empty", "hard"):
            why = "filler"
        elif kind == "soft" and (h.score < policy.soft_min_lp or (no_speech_prob is not None and no_speech_prob > policy.soft_max_ns)):
            why = "filler"
        else:
            # raw_text (pre-collapse) carries the loop signal; h.score already carries LOOP_PENALTY
            why = guard.unreliable(h.score, h.compression_ratio, no_speech_prob, policy, lang)
        if why is None:
            kept.append(h)
        elif i == 0:
            top_reason = why
    return kept, top_reason


def transcribe(
    audio: np.ndarray,
    lang: str,
    user_id: str | None = None,
    n_best: int = 5,
    *,
    model: str | None = None,
    num_beams: int | None = None,
    context: str | None = None,
    vocab: list[str] | None = None,
    policy: guard.Policy | None = None,
) -> ASRResult:
    """Transcribe <=30 s of 16 kHz mono float32 audio into an n-best list.

    `model` (registry key or HF id, e.g. "large-v3") overrides the per-language
    default; meant for benchmarking. `user_id` selects the user's LoRA adapter from
    `data/adapters/<user_id>/` when its meta.json says `use_adapter` (validation WER
    not worse than base) and it was trained on the selected base model; otherwise the
    base model is used. `adapter_id` reports which adapter decoded (None = base).
    Model loading happens outside the timed "asr" block and is tracked in
    `models.STATS.load_ms`.

    `vocab` (names, frequent phrases) and `context` (the last turn) become a short Whisper decoder prompt
    (contextual biasing, <= 40 tokens, language's script only); it is never echoed into the output.
    `policy` overrides `guard.POLICY` (ANKAHI_ASR_GUARD=0 disables VAD trimming, filtering, biasing).
    """
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {LANGS}, got {lang!r}")
    audio = check_audio(audio)
    pol = policy or guard.POLICY
    spec = models.resolve(lang, model)

    span = None
    if pol.enabled and pol.vad_trim:
        with timed("asr") as t0:
            audio, span = trim_nonspeech(audio)
        if span is None:
            return _sentinel(lang, spec.model_id, None, t0.timing, "vad")

    loaded = models.get(spec)
    user_id = adapters.effective_id(user_id, spec.model_id)  # per-language alias, e.g. "dhruv" -> DHRUV_HI_VAANI
    path = adapters.resolve(user_id, spec.model_id)
    prompt_text = None
    speech_s = (span[1] - span[0] - 2 * vad_mod.PAD_S) if span else audio.size / 16000
    if pol.enabled and pol.bias and (vocab or context) and speech_s >= pol.bias_min_speech_s:
        prompt_text = guard.build_prompt_text(lang, vocab, context, tokenizer=loaded.processor.tokenizer) or None
    with adapters.infer_lock:
        adapter_id = adapters.activate(loaded, user_id, path)
        with timed("asr") as t:
            res = decode_nbest_ex(loaded.model, loaded.processor, audio, lang, n_best=n_best, num_beams=num_beams, prompt_text=prompt_text)
    ns = None if res.no_speech_prob is None else round(res.no_speech_prob, 4)
    common = dict(no_speech_prob=ns, speech_span_s=span, prompt_text=prompt_text)

    kept, top_reason = (screen(res.hyps, lang, res.no_speech_prob, pol) if pol.enabled else (res.hyps, None))
    if not kept:
        return _sentinel(lang, spec.model_id, adapter_id, t.timing, top_reason or "no_speech", **common)
    hyps = [Hypothesis(text=h.text, score=round(h.score, 4), rank=i, word_conf=h.word_conf,
                       compression_ratio=round(h.compression_ratio, 3)) for i, h in enumerate(kept)]
    return ASRResult(lang=lang, hypotheses=hyps, model_id=spec.model_id, adapter_id=adapter_id, timing=t.timing,
                     reliable=top_reason is None, reject_reason=top_reason, **common)
