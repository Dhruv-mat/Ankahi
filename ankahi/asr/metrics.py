"""WER / CER utilities with language-aware normalisation (hi/en/ta).

normalize(): NFC, lowercase, apostrophes removed, other punctuation (incl. Devanagari
danda । and double danda ॥) replaced by a space, whitespace collapsed. For Hindi the
nukta (U+093C) is stripped so फ़/फ, ज़/ज etc. match. Combining marks (matras,
viramas) are kept.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable

import jiwer

NUKTA = "़"
_APOSTROPHES = "'‘’ʼ`"
_EXTRA_PUNCT = "।॥"  # । ॥ (already category Po, listed for clarity)


def _normalize_strict(text: str, lang: str = "en") -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    if lang == "hi":
        # NFC keeps nukta letters like U+095E decomposed (composition exclusions),
        # so dropping U+093C covers both precomposed and decomposed forms.
        t = unicodedata.normalize("NFD", t).replace(NUKTA, "")
        t = unicodedata.normalize("NFC", t)
    for a in _APOSTROPHES:
        t = t.replace(a, "")
    t = "".join(" " if (unicodedata.category(c).startswith("P") or c in _EXTRA_PUNCT) else c for c in t)
    return re.sub(r"\s+", " ", t).strip()


def normalize(text: str, lang: str = "en", level: str = "strict") -> str:
    """level="strict" (default, the original behaviour) or "indic" (see hinglish.py)."""
    if level == "strict":
        return _normalize_strict(text, lang)
    if level == "indic":
        from ankahi.asr.hinglish import normalize_indic

        return normalize_indic(text, lang)
    raise ValueError(f"unknown normalisation level {level!r}")


def _score(fn, ref: str, hyp: str, lang: str, level: str = "strict") -> float:
    r, h = normalize(ref, lang, level), normalize(hyp, lang, level)
    if not r:
        return 0.0 if not h else 1.0
    return float(fn(r, h))


def wer(ref: str, hyp: str, lang: str = "en", level: str = "strict") -> float:
    return _score(jiwer.wer, ref, hyp, lang, level)


def cer(ref: str, hyp: str, lang: str = "en", level: str = "strict") -> float:
    return _score(jiwer.cer, ref, hyp, lang, level)


def wer_indic(ref: str, hyp: str, lang: str = "en") -> float:
    return wer(ref, hyp, lang, "indic")


def cer_indic(ref: str, hyp: str, lang: str = "en") -> float:
    return cer(ref, hyp, lang, "indic")


def wer_translit(ref: str, hyp: str, lang: str = "hi") -> float:
    from ankahi.asr.hinglish import translit_wer

    return translit_wer(ref, hyp, lang)


def cer_translit(ref: str, hyp: str, lang: str = "hi") -> float:
    from ankahi.asr.hinglish import translit_cer

    return translit_cer(ref, hyp, lang)


def score_all(ref: str, hyp: str, lang: str = "hi") -> dict[str, float]:
    """Strict / indic / transliteration-aware WER and CER for one pair."""
    return {
        "wer_strict": wer(ref, hyp, lang),
        "wer_indic": wer_indic(ref, hyp, lang),
        "wer_translit": wer_translit(ref, hyp, lang),
        "cer_strict": cer(ref, hyp, lang),
        "cer_indic": cer_indic(ref, hyp, lang),
        "cer_translit": cer_translit(ref, hyp, lang),
    }


METRICS: dict[str, Callable[[str, str, str], float]] = {"wer": wer, "cer": cer}


def oracle(hyps: Iterable, ref: str, metric: str | Callable = "wer", lang: str = "en") -> float:
    """Best (minimum) error over an n-best list. `hyps` may be strings or Hypothesis objects."""
    fn = METRICS[metric] if isinstance(metric, str) else metric
    texts = [h if isinstance(h, str) else h.text for h in hyps]
    if not texts:
        raise ValueError("oracle() needs at least one hypothesis")
    return min(fn(ref, t, lang) for t in texts)
