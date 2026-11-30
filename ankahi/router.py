"""Tiered routing of one utterance (docs/router-notes.md): cheapest tier that is good enough.

    from ankahi.router import route
    r = route(audio_16k, "hi", user_id="u1", history=[...], vocab=[...], video_path=None)
    r.tier, r.sentence, r.candidates, r.confidence, r.needs_confirm, r.timings

Tiers (`RouteResult.tier`):
    "asr"                ASR is confident (reliable, n-best agree, clean decode, no low-ASR flag): answered
                         without the LLM (the corrector's skip path only snaps personal-vocabulary spellings).
    "phrasebank+correct" ASR is not confident and the user's enrolled phrase bank has a clear audio(-visual)
                         match: the bank phrase is merged with the corrector's output.
    "correct"            ASR not confident, no usable bank match: the corrector (Gemma) works from the n-best.
    "none"               nothing intelligible (no speech / unreliable-empty) and no bank match: "Didn't catch that".

The personal-LoRA ASR is used when the user has a validated adapter (`transcribe(..., user_id=...)` falls back
to the base model otherwise). Every stage goes through `ankahi.api.stages` (lazy imports, easy to mock).
Stage timings returned: asr, match (only when run), correct.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ankahi.api import stages
from ankahi.asr.metrics import normalize
from ankahi.types import ASRResult, Correction, Timing

log = logging.getLogger("ankahi.router")

Tier = Literal["asr", "asr+phrasebank", "phrasebank+correct", "correct", "none"]

# Phrase-bank acceptance. Scores are fused z-scores over the bank's phrases (ankahi.match.fusion), so the
# maximum possible top-1 z for a bank of n phrases is (n-1)/sqrt(n): MIN_BANK_PHRASES keeps the threshold
# reachable. UNTUNED: no personal bank existed when this was written; calibrate on the user's bank
# (scripts/match_eval.py) before trusting it.
MATCH_MIN_Z = float(os.getenv("ANKAHI_MATCH_MIN_Z", "2.0"))  # top-1 fused z
MATCH_MIN_MARGIN = float(os.getenv("ANKAHI_MATCH_MIN_MARGIN", "0.3"))  # top-1 minus top-2 fused z
MIN_BANK_PHRASES = 6
BANK_MAX_CONF = 0.85
K = 3  # candidates returned for the patient-pick UI


@dataclass
class RouteResult:
    tier: Tier
    asr: ASRResult
    correction: Correction  # the merged final answer (sentence / confidence / needs_confirm)
    candidates: list[str]
    match: list[dict] = field(default_factory=list)  # top phrase-bank hits (empty when the bank was not used)
    timings: list[Timing] = field(default_factory=list)

    @property
    def sentence(self) -> str:
        return self.correction.sentence

    @property
    def confidence(self) -> float:
        return self.correction.confidence

    @property
    def needs_confirm(self) -> bool:
        return self.correction.needs_confirm


def _timed(stage: str, out: list[Timing], fn, *a, **kw):
    t0 = time.perf_counter()
    try:
        return fn(*a, **kw)
    finally:
        out.append(Timing(stage=stage, ms=round((time.perf_counter() - t0) * 1000, 1)))


def accept_match(hits: list[dict], n_phrases: int) -> bool:
    """Does the top phrase-bank hit clear the threshold (and a margin over the runner-up)?"""
    if not hits or n_phrases < MIN_BANK_PHRASES:
        return False
    top = hits[0]["score"]
    margin = top - hits[1]["score"] if len(hits) > 1 else top
    return top >= MATCH_MIN_Z and margin >= MATCH_MIN_MARGIN


def _agrees(bank_text: str, cands: list[str], lang: str) -> bool:
    """The bank phrase says the same thing as one of the candidates (equal, or one contains the other)."""
    b = normalize(bank_text, lang)
    for c in cands:
        n = normalize(c, lang)
        if n and (n == b or n in b or b in n):
            return True
    return False


def _bank_conf(hits: list[dict]) -> float:
    margin = hits[0]["score"] - hits[1]["score"] if len(hits) > 1 else 0.0
    return round(min(BANK_MAX_CONF, 0.5 + 0.1 * (hits[0]["score"] - MATCH_MIN_Z) + 0.1 * margin), 4)


def _dedup(lists: list[list[str]], lang: str, k: int) -> list[str]:
    """Round-robin merge of candidate lists, de-duplicated on normalised text, at most k."""
    out: list[str] = []
    seen: set[str] = set()
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i < len(lst):
                t = lst[i].strip()
                key = normalize(t, lang)
                if key and key not in seen:
                    seen.add(key)
                    out.append(t)
    return out[:k]


def _merge(asr: ASRResult, c: Correction, hits: list[dict], asr_cands: list[str]) -> tuple[Correction, list[str]]:
    """Combine the corrector's output with the accepted phrase-bank hit(s)."""
    lang = asr.lang
    bank = hits[0]
    bank_cands = [h["text"] for h in hits]
    same = bool(c.sentence) and normalize(bank["text"], lang) == normalize(c.sentence, lang)
    if same:  # two independent signals (what was heard, what was matched) agree
        merged = c.model_copy(update={
            "sentence": bank["text"],
            "confidence": round(min(1.0, max(c.confidence, _bank_conf(hits)) + 0.1), 4),
            "needs_confirm": not asr.reliable,
        })
        order = [[bank["text"]], bank_cands[1:], asr_cands]
    elif c.no_speech or c.needs_confirm:  # the corrector has little to offer: the bank phrase leads, the user confirms
        merged = c.model_copy(update={
            "sentence": bank["text"], "confidence": _bank_conf(hits), "needs_confirm": True,
            "no_speech": False, "mode": "select", "source_rank": None,
        })
        order = [[bank["text"]], asr_cands[:1], bank_cands[1:], asr_cands[1:]]
    else:  # the corrector is confident but disagrees with the bank: keep it, ask, offer the bank phrase
        merged = c.model_copy(update={"needs_confirm": True})
        order = [[c.sentence], bank_cands[:1], asr_cands[1:], bank_cands[1:]]
    return merged, _dedup(order, lang, K)


def route(
    audio: np.ndarray,
    lang: str,
    user_id: str | None = None,
    history: list[str] | None = None,
    vocab: list[str] | None = None,
    video_path: str | None = None,
    backend: str | None = None,  # None = per-language default (config.corrector_backend)
) -> RouteResult:
    history, vocab = list(history or []), list(vocab or [])
    timings: list[Timing] = []

    asr = _timed("asr", timings, stages.transcribe, audio, lang, user_id, history[-1] if history else None, vocab)
    confident = stages.should_skip(asr)  # reliable, n-best agree, decode clean, not low-ASR, not a filler

    hits: list[dict] = []
    n_phrases = 0
    # The bank is consulted whenever the user has one (stages.phrase_match returns ([], 0) cheaply otherwise), also
    # when the ASR is confident: confident-but-wrong decodes of a phrase the user enrolled are exactly what it is for.
    if asr.reject_reason != "vad" and (not confident or stages.has_phrase_bank(user_id)):  # silence never goes to the bank
        top = asr.hypotheses[0]
        hits, n_phrases = _timed("match", timings, stages.phrase_match, audio, user_id, video_path, K,
                                 top.score if top.text else None, asr.no_speech_prob)
    use_bank = accept_match(hits, n_phrases)

    correction = _timed("correct", timings, stages.correct, asr, history, vocab, backend)
    asr_cands = [] if correction.no_speech else stages.candidates(asr, correction, K)

    if confident and not correction.no_speech:
        tier: Tier = "asr"
        cands = asr_cands
        if use_bank and not _agrees(hits[0]["text"], asr_cands, lang):
            # confident ASR, but a clearly matched enrolled phrase says something else: keep the ASR sentence first,
            # offer the phrase as the next option and ask the patient to confirm (never override silently)
            tier = "asr+phrasebank"
            correction = correction.model_copy(update={"needs_confirm": True})
            cands = _dedup([asr_cands[:1], [hits[0]["text"]], asr_cands[1:]], lang, K)
    elif use_bank:
        tier = "phrasebank+correct"
        correction, cands = _merge(asr, correction, hits, asr_cands)
    elif correction.no_speech:
        tier, cands = "none", []
    else:
        tier, cands = "correct", asr_cands
    log.info("route tier=%s lang=%s confident=%s bank_hits=%s", tier, lang, confident, [round(h["score"], 2) for h in hits])
    return RouteResult(tier=tier, asr=asr, correction=correction, candidates=cands,
                       match=hits if tier in ("asr+phrasebank", "phrasebank+correct") else [], timings=timings)
