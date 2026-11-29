"""Validation of the LLM reply and confidence blending (no network, pure functions)."""

from __future__ import annotations

import difflib
import math
from difflib import SequenceMatcher

from pydantic import BaseModel, Field, ValidationError, field_validator

from ankahi.asr.metrics import cer, normalize
from ankahi.correct.prompt import hypothesis_weights
from ankahi.types import ASRResult

# Unicode letter ranges per expected script.
_SCRIPTS = {
    "hi": (0x0900, 0x097F),
    "ta": (0x0B80, 0x0BFF),
}

# Blend weights for the final confidence.
W_LLM, W_AGREE, W_ASR = 0.45, 0.40, 0.15
AGREEMENT_MIN = 0.35  # below this, ask the user even if the blend is high
SUPPORT_MIN = 0.8  # share of output words found in hypotheses/history/vocab
TOKEN_SIM = 0.75
# Agreement uses flatter weights than the prompt (softmax scale 2 instead of 8): with peaked
# weights the top-1 alone dominates and garbage lists "agree" with their own top-1.
AGREE_SCALE = 2.0  # SequenceMatcher ratio to count a word as "supported" by a near match


def _clip_conf(v: float) -> float:
    if v != v:  # NaN
        raise ValueError("confidence is NaN")
    # Some models answer on a 0-100 scale.
    if 1.0 < v <= 100.0:
        v = v / 100.0
    return min(1.0, max(0.0, v))


class LLMReply(BaseModel):
    """Schema the LLM must satisfy (mirrors prompt.SCHEMA)."""

    sentence: str = Field(min_length=1)
    confidence: float
    mode: str
    source_rank: int | None = None

    @field_validator("sentence")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("empty sentence")
        return v

    @field_validator("confidence")
    @classmethod
    def _clip(cls, v: float) -> float:
        return _clip_conf(v)

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        if v not in ("select", "edit"):
            raise ValueError(f"mode must be select|edit, got {v!r}")
        return v


class PickReply(BaseModel):
    """v2 schema: index into the numbered n-best, optional minimal edit of that hypothesis."""

    choice: int = Field(ge=0)
    edit: str | None = None
    confidence: float = 0.5

    @field_validator("edit")
    @classmethod
    def _edit(cls, v: str | None) -> str | None:
        v = " ".join(v.split()) if isinstance(v, str) else None
        return v or None

    @field_validator("confidence")
    @classmethod
    def _clip(cls, v: float) -> float:
        return _clip_conf(v)


def validate_pick(obj: dict, n_hyps: int) -> PickReply:
    """Raises pydantic.ValidationError on a bad reply or a choice outside the n-best list."""
    r = PickReply.model_validate(obj)
    if r.choice >= n_hyps:
        raise ValueError(f"choice {r.choice} out of range (n-best has {n_hyps})")
    return r


MAX_EDIT_FRAC = 0.2


def word_edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def edit_ok(edit: str, hyp: str, lang: str) -> bool:
    """A v2 edit is only accepted if it is a minimal edit of the chosen hypothesis, in its script.

    Word-level edit distance <= max(1, 20% of the hypothesis words); same script (no translation).
    """
    a, b = normalize(hyp, lang).split(), normalize(edit, lang).split()
    if not b:
        return False
    limit = max(1, int(MAX_EDIT_FRAC * len(a) + 1e-9))
    return word_edit_distance(a, b) <= limit and script_ok(edit, hyp, lang)


def protected_ok(edit: str, hyp, lang: str, thr: float = 0.5) -> bool:
    """v3 guard: an edit may only change low-confidence words of the chosen hypothesis (arXiv:2509.25048).

    Word-aligns `edit` against `hyp.text`; True unless a word whose ASR confidence is >= thr is replaced
    or deleted. Without per-word confidence nothing is protected (True). Insertions are allowed (the
    20 % edit-distance guard bounds them).
    """
    wc = hyp.word_conf
    words = hyp.text.split()
    if not wc or [w for w, _ in wc] != words:
        return True
    a, conf = [], []
    for w, (_, p) in zip(words, wc):
        n = normalize(w, lang)
        if n:
            a.append(n)
            conf.append(p)
    b = [n for n in (normalize(w, lang) for w in edit.split()) if n]
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op in ("replace", "delete") and any(conf[i] >= thr for i in range(i1, i2)):
            return False
    return True


def validate_reply(obj: dict) -> LLMReply:
    """Raises pydantic.ValidationError on a bad reply."""
    return LLMReply.model_validate(obj)


def script_fraction(text: str, lang: str) -> float:
    """Share of letters written in the language's script (Latin a-z for en)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if lang == "en":
        hit = sum(1 for c in letters if c.isascii())
    else:
        lo, hi = _SCRIPTS[lang]
        # Combining marks (matras) are not isalpha() for every char; count via code point.
        hit = sum(1 for c in letters if lo <= ord(c) <= hi)
    return hit / len(letters)


def script_ok(out: str, top1: str, lang: str) -> bool:
    """Output must be in the same script as the hypotheses (no translation/transliteration)."""
    expected = script_fraction(top1, lang)
    return script_fraction(out, lang) >= expected - 0.3


def similarity(a: str, b: str, lang: str) -> float:
    """1 - CER mapped so CER 0 -> 1.0 and CER >= 0.5 -> 0.0."""
    if not normalize(a, lang) and not normalize(b, lang):
        return 1.0
    return max(0.0, 1.0 - 2.0 * min(1.0, cer(a, b, lang)))


def agreement(sentence: str, asr: ASRResult, weights: list[float] | None = None) -> float:
    """Score-weighted share of hypotheses close to the output (soft, CER based)."""
    if weights is None:
        weights = hypothesis_weights([h.score for h in asr.hypotheses], AGREE_SCALE)
    return sum(w * similarity(h.text, sentence, asr.lang) for h, w in zip(asr.hypotheses, weights))


def support(sentence: str, asr: ASRResult, history: list[str], vocab: list[str]) -> float:
    """Share of output words that appear (exactly or nearly) in hypotheses, history or vocab."""
    lang = asr.lang
    words = normalize(sentence, lang).split()
    if not words:
        return 0.0
    pool: set[str] = set()
    for t in [h.text for h in asr.hypotheses] + list(history) + list(vocab):
        pool.update(normalize(t, lang).split())
    ok = 0
    for w in words:
        if w in pool or any(SequenceMatcher(None, w, p).ratio() >= TOKEN_SIM for p in pool):
            ok += 1
    return ok / len(words)


def asr_quality(asr: ASRResult, weights: list[float]) -> float:
    """exp(weighted mean token log-prob): ~0.8 for a clean decode, <0.1 for garbage."""
    s = sum(w * h.score for h, w in zip(asr.hypotheses, weights))
    return max(0.0, min(1.0, math.exp(s)))


def blend(llm_conf: float, agree: float, quality: float, supp: float) -> float:
    c = W_LLM * llm_conf + W_AGREE * agree + W_ASR * quality
    return max(0.0, min(1.0, c * supp))


__all__ = [
    "LLMReply",
    "ValidationError",
    "validate_reply",
    "validate_pick",
    "PickReply",
    "edit_ok",
    "protected_ok",
    "word_edit_distance",
    "script_ok",
    "agreement",
    "support",
    "asr_quality",
    "blend",
    "similarity",
]
