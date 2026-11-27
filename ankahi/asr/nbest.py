"""Real n-best decoding for Whisper-family models.

`WhisperForConditionalGeneration.generate(num_return_sequences>1)` repeats the input
and returns N identical copies of the top-1 (transformers 4.57, see
docs/research/asr.md section 5). We bypass Whisper's generate and call the generic
`GenerationMixin.generate` with an explicit decoder prompt
`<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>` and beam search.

Score = mean per-token log-prob of the generated tokens (EOS included, prompt
excluded), computed from the beam's processed log-softmax scores via
`compute_transition_scores`. Hypotheses are deduped on whitespace-normalised text,
sorted by score (best first) and ranked 0..k-1 contiguously.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from transformers.generation import GenerationMixin

from ankahi.asr.metrics import normalize

SR = 16000
MAX_SECONDS = 30.0


def check_audio(audio) -> np.ndarray:
    a = np.asarray(audio)
    if a.ndim != 1:
        raise ValueError(f"audio must be 1-D mono 16 kHz, got shape {a.shape}")
    if a.size == 0:
        raise ValueError("audio is empty")
    if a.size / SR > MAX_SECONDS:
        raise ValueError(f"clip is {a.size / SR:.1f}s; n-best ASR supports <= {MAX_SECONDS:.0f}s (chunk/VAD upstream)")
    a = a.astype(np.float32, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("audio contains NaN/inf")
    return a


def prompt_ids(tokenizer, lang: str) -> list[int]:
    toks = ["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"]
    ids = tokenizer.convert_tokens_to_ids(toks)
    if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids:
        raise ValueError(f"tokenizer is missing one of {toks}")
    return ids


def _ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@torch.inference_mode()
def decode_nbest(
    model,
    processor,
    audio: np.ndarray,
    lang: str,
    n_best: int = 5,
    num_beams: int | None = None,
) -> list[tuple[str, float]]:
    """Return up to n_best (text, mean_logprob) pairs, distinct, best first."""
    if n_best < 1:
        raise ValueError("n_best must be >= 1")
    audio = check_audio(audio)
    num_beams = num_beams or max(8, 2 * n_best)
    feats = processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features
    feats = feats.to(model.device, dtype=model.dtype)
    prompt = prompt_ids(processor.tokenizer, lang)
    decoder_input_ids = torch.tensor([prompt], device=model.device)
    max_new = model.config.max_target_positions - len(prompt)
    out = GenerationMixin.generate(
        model,
        input_features=feats,
        decoder_input_ids=decoder_input_ids,
        num_beams=num_beams,
        num_return_sequences=num_beams,  # take all beams, then dedupe down to n_best
        output_scores=True,
        return_dict_in_generate=True,
        max_new_tokens=max_new,
        length_penalty=1.0,
        do_sample=False,
    )
    trans = model.compute_transition_scores(out.sequences, out.scores, out.beam_indices, normalize_logits=False)
    valid = out.beam_indices[:, : trans.shape[1]] >= 0
    trans = trans.float().masked_fill(~valid, 0.0)
    n_tok = valid.sum(dim=1).clamp(min=1)
    mean_lp = (trans.sum(dim=1) / n_tok).tolist()

    texts = processor.batch_decode(out.sequences[:, len(prompt):], skip_special_tokens=True)
    # Dedupe on normalised text: beams that differ only in case/punctuation are the
    # same hypothesis to the corrector. Keep the best-scoring surface form of each.
    best: dict[str, tuple[str, float]] = {}
    for text, score in zip(texts, mean_lp):
        t, key = _ws(text), normalize(text, lang)
        if key not in best or score > best[key][1]:
            best[key] = (t, score)
    if len(best) > 1:
        best.pop("", None)  # an empty beam is useless when real text exists
    ranked = sorted(best.values(), key=lambda ts: ts[1], reverse=True)
    return ranked[:n_best]
