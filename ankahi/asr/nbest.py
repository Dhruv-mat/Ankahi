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

import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers.generation import GenerationMixin

from ankahi.asr import guard
from ankahi.asr.metrics import normalize

log = logging.getLogger(__name__)

SR = 16000
MAX_SECONDS = 30.0

# ------------------------------------------------------------------ repetition / length guard
# Whisper beam search loops ("Hey, hey, hey ...", one TORGO word repeated 444 times) on hard
# audio. Three independent layers (docs/asr-notes.md "Repetition / length guard" has the
# calibration and the dev evaluation behind the numbers):
#   1. duration-aware cap on generated tokens                                   (ON)
#   2. repetition control inside beam search (no_repeat_ngram_size / repetition_penalty)
#                                                                                (OFF: hurt Hindi and legitimate repeats)
#   3. post-hoc collapse of any 1..8-word phrase repeated more than GuardConfig.collapse_k (3) times in a row
#                                                                                (ON)
# A collapsed hypothesis is a stub of a loop, not a trustworthy transcript: its score is lowered by
# LOOP_PENALTY so it ranks last and the corrector's low-ASR-score rule asks the user to confirm.
# Env overrides (for experiments) are read once at import; tests/experiments may also replace
# `nbest.GUARD` with `dataclasses.replace(nbest.GUARD, ...)`.

# Whisper tokens per second of audio: 99th percentile over FLEURS-train clips (and TORGO
# train/val for en), per language; see scripts/asr_guard_calibrate.py. Margin 1.5 on top.
TOKENS_PER_SEC = {"en": 3.9, "hi": 17.4, "ta": 15.2}
LEN_MARGIN = 1.5
LEN_BASE = 16  # fixed extra tokens: punctuation, casing, very short clips


def _env(name: str, default, cast):
    v = os.environ.get(name)
    return default if v is None or v == "" else cast(v)


@dataclass(frozen=True)
class GuardConfig:
    length_cap: bool = True
    margin: float = LEN_MARGIN
    base: int = LEN_BASE
    no_repeat_ngram_size: int = 0  # 0 = off
    repetition_penalty: float = 1.0  # 1.0 = off
    collapse_k: int = 3  # 0 = off


GUARD = GuardConfig(
    length_cap=bool(_env("ANKAHI_ASR_LEN_CAP", 1, int)),
    margin=_env("ANKAHI_ASR_LEN_MARGIN", LEN_MARGIN, float),
    base=_env("ANKAHI_ASR_LEN_BASE", LEN_BASE, int),
    no_repeat_ngram_size=_env("ANKAHI_ASR_NO_REPEAT_NGRAM", 0, int),
    repetition_penalty=_env("ANKAHI_ASR_REP_PENALTY", 1.0, float),
    collapse_k=_env("ANKAHI_ASR_COLLAPSE_K", 3, int),
)


def max_new_tokens(audio_s: float, lang: str, limit: int, cfg: GuardConfig | None = None) -> int:
    """Generation cap for a clip of `audio_s` seconds: min(limit, ceil(s*rate*margin) + base)."""
    cfg = cfg or GUARD
    if not cfg.length_cap:
        return limit
    cap = math.ceil(audio_s * TOKENS_PER_SEC[lang] * cfg.margin) + cfg.base
    return max(1, min(limit, cap))


def _wkey(w: str) -> str:
    """Comparison key for a word: lowercase, punctuation/symbols dropped (marks kept: Indic matras)."""
    return "".join(c for c in w.lower() if unicodedata.category(c)[0] not in "PSZC")


LOOP_PENALTY = 3.0  # subtracted from the mean log-prob of a hypothesis whose loop was collapsed
COLLAPSE_MAX_N = 8  # longest repeated phrase (words) the collapser looks for


def collapse_loops(text: str, k: int = 3, max_n: int = COLLAPSE_MAX_N) -> str:
    """Collapse any 1..max_n-word (default 8) sequence repeated more than `k` times consecutively to ONE
    occurrence (first surface form kept). Runs of <= k are legitimate ("no no no") and untouched."""
    if k <= 0:
        return text
    words = text.split()
    keys = [_wkey(w) for w in words]
    changed = True
    while changed:
        changed = False
        for n in range(1, max_n + 1):
            i = 0
            while i + n <= len(words):
                c = 1
                while keys[i + c * n : i + (c + 1) * n] == keys[i : i + n] and i + (c + 1) * n <= len(words):
                    c += 1
                if c > k:
                    del words[i + n : i + c * n]
                    del keys[i + n : i + c * n]
                    changed = True
                i += 1
    return " ".join(words)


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




def no_speech_token_id(tokenizer) -> int | None:
    """Id of `<|nospeech|>` (large-v3 / turbo) or `<|nocaptions|>` (older multilingual vocab)."""
    for tok in ("<|nospeech|>", "<|nocaptions|>"):
        i = tokenizer.convert_tokens_to_ids(tok)
        if i is not None and i != tokenizer.unk_token_id:
            return int(i)
    return None


def prefix_ids(tokenizer, prompt_text: str | None) -> list[int]:
    """`<|startofprev|> prompt tokens` (Whisper's previous-text conditioning), <= guard.MAX_PROMPT_TOKENS tokens."""
    if not prompt_text:
        return []
    ids = [int(i) for i in tokenizer.get_prompt_ids(prompt_text)]  # [<|startofprev|>, tokens...]
    return ids[: 1 + guard.MAX_PROMPT_TOKENS]


def word_confidences(tokenizer, token_ids: list[int], logprobs: list[float], text: str) -> list[tuple[str, float]] | None:
    """Aggregate per-token probabilities into per-word confidences (min token probability over the word's tokens).

    Words are `text.split()` of the decoded hypothesis; returns None when the token stream cannot be aligned to
    `text` (e.g. the text was edited after decoding). Handles byte-level tokens that split a character."""
    if not token_ids or len(token_ids) != len(logprobs) or len(token_ids) > 300:
        return None
    limit = tokenizer.eos_token_id  # ids >= <|endoftext|> are special tokens (EOS, language, timestamps ...)
    owners: list[tuple[int, ...]] = []  # token indices owning each decoded character
    prev = ""
    ids: list[int] = []
    pending: list[int] = []  # tokens that only completed half a UTF-8 character so far
    for i, tid in enumerate(token_ids):
        if tid >= limit:
            continue
        ids.append(tid)
        pending.append(i)
        cur = tokenizer.decode(ids, skip_special_tokens=True).rstrip("�")
        if not cur.startswith(prev):
            return None
        if len(cur) > len(prev):
            owners.extend([tuple(pending)] * (len(cur) - len(prev)))
            pending = []
        prev = cur
    if len(owners) != len(prev):
        return None
    words: list[tuple[str, float]] = []
    j = 0
    for w in prev.split():
        k = prev.index(w, j)
        toks = {t for o in owners[k : k + len(w)] for t in o}
        words.append((w, round(math.exp(min(logprobs[t] for t in toks)), 4)))
        j = k + len(w)
    return words if [w for w, _ in words] == text.split() else None


@dataclass
class RawHyp:
    text: str  # after echo strip + loop collapse + whitespace normalisation
    score: float  # mean token log-prob (minus LOOP_PENALTY when a loop was collapsed)
    raw_text: str  # as decoded
    compression_ratio: float  # gzip ratio of raw_text
    collapsed: bool
    word_conf: list[tuple[str, float]] | None = None


@dataclass
class NBest:
    hyps: list[RawHyp] = field(default_factory=list)
    no_speech_prob: float | None = None  # P(<|nospeech|>) at the <|startoftranscript|> step (Whisper's rule)
    prompt_text: str = ""


@torch.inference_mode()
def decode_nbest_ex(
    model,
    processor,
    audio: np.ndarray,
    lang: str,
    n_best: int = 5,
    num_beams: int | None = None,
    prompt_text: str | None = None,
    with_word_conf: bool = True,
) -> NBest:
    """Full decode: n-best with raw text, compression ratio, per-word confidence and the no-speech probability.

    `prompt_text` conditions the decoder (contextual biasing); it is NOT part of the returned text, and an
    echo of it in the output is stripped (guard.strip_prompt_echo)."""
    if n_best < 1:
        raise ValueError("n_best must be >= 1")
    audio = check_audio(audio)
    num_beams = num_beams or max(8, 2 * n_best)
    tok = processor.tokenizer
    feats = processor.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features
    feats = feats.to(model.device, dtype=model.dtype)
    base = prompt_ids(tok, lang)
    prefix = prefix_ids(tok, prompt_text)
    prompt = prefix + base
    decoder_input_ids = torch.tensor([prompt], device=model.device)
    limit = model.config.max_target_positions - len(prompt)
    g = GUARD
    max_new = max_new_tokens(audio.size / SR, lang, limit, g)
    extra = {}
    if g.no_repeat_ngram_size > 0:
        extra["no_repeat_ngram_size"] = g.no_repeat_ngram_size
    if g.repetition_penalty != 1.0:
        extra["repetition_penalty"] = g.repetition_penalty

    # One encoder pass shared by the no-speech probe and beam search.
    enc = model.get_encoder()(input_features=feats)
    ns_prob = None
    ns_id = no_speech_token_id(tok)
    if ns_id is not None:
        # Whisper's rule: softmax of the logits at the <|startoftranscript|> position (index len(prefix)).
        logits = model(encoder_outputs=enc, decoder_input_ids=decoder_input_ids).logits[0, len(prefix)]
        ns_prob = float(torch.softmax(logits.float(), dim=-1)[ns_id])

    out = GenerationMixin.generate(
        model,
        encoder_outputs=enc,
        decoder_input_ids=decoder_input_ids,
        num_beams=num_beams,
        num_return_sequences=num_beams,  # take all beams, then dedupe down to n_best
        output_scores=True,
        return_dict_in_generate=True,
        max_new_tokens=max_new,
        length_penalty=1.0,
        do_sample=False,
        **extra,
    )
    trans = model.compute_transition_scores(out.sequences, out.scores, out.beam_indices, normalize_logits=False)
    valid = out.beam_indices[:, : trans.shape[1]] >= 0
    trans = trans.float().masked_fill(~valid, 0.0)
    n_tok = valid.sum(dim=1).clamp(min=1)
    mean_lp = (trans.sum(dim=1) / n_tok).tolist()

    gen = out.sequences[:, len(prompt):]
    texts = processor.batch_decode(gen, skip_special_tokens=True)
    # Dedupe on normalised text: beams that differ only in case/punctuation are the
    # same hypothesis to the corrector. Keep the best-scoring surface form of each.
    best: dict[str, tuple[RawHyp, int]] = {}
    for row, (raw, score) in enumerate(zip(texts, mean_lp)):
        raw_ws = _ws(raw)
        cr = guard.compression_ratio(raw_ws)
        echo_stripped = guard.strip_prompt_echo(raw_ws, prompt_text or "", lang) if prompt_text else raw_ws
        text = collapse_loops(echo_stripped, g.collapse_k)
        collapsed = text != _ws(echo_stripped) and g.collapse_k > 0
        if collapsed:
            log.info("collapsed repetition loop (%d -> %d words): %r", len(raw.split()), len(text.split()), raw_ws[:120])
            score -= LOOP_PENALTY
        t, key = _ws(text), normalize(text, lang)
        if key not in best or score > best[key][0].score:
            best[key] = (RawHyp(t, score, raw_ws, cr, collapsed), row)
    if len(best) > 1:
        best.pop("", None)  # an empty beam is useless when real text exists
    ranked = sorted(best.values(), key=lambda hr: hr[0].score, reverse=True)[:n_best]
    if with_word_conf:
        for h, row in ranked:
            if h.collapsed or h.text != h.raw_text:
                continue  # edited after decoding: no faithful token alignment
            nt = int(n_tok[row])
            h.word_conf = word_confidences(tok, gen[row, :nt].tolist(), trans[row, :nt].tolist(), h.text)
    return NBest([h for h, _ in ranked], ns_prob, prompt_text or "")


def decode_nbest(
    model,
    processor,
    audio: np.ndarray,
    lang: str,
    n_best: int = 5,
    num_beams: int | None = None,
) -> list[tuple[str, float]]:
    """Return up to n_best (text, mean_logprob) pairs, distinct, best first (no guard, no biasing)."""
    res = decode_nbest_ex(model, processor, audio, lang, n_best, num_beams, with_word_conf=False)
    return [(h.text, h.score) for h in res.hyps]
