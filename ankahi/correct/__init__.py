"""Ankahi correction layer: ASR n-best -> one intended sentence + confidence.

    from ankahi.correct import correct
    c = correct(asr_result, history=["..."], vocab=["Meera"], backend="ollama")

One LLM call per utterance (no agent loop). Modes:
- select: the LLM picked a hypothesis unchanged (MONA LISA-style scoring adjustment).
- edit: minimal edit of the hypotheses (HyPoradise-style generative correction).
- fallback_top1: LLM unavailable / invalid reply -> ASR top-1, low confidence, must confirm.

Confidence = blend of LLM self-report, score-weighted hypothesis agreement (CER based) and ASR
decode quality, scaled by the share of output words supported by hypotheses/history/vocab.
See docs/correction-notes.md.
"""

from __future__ import annotations

import difflib
import logging
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from ankahi.asr.metrics import normalize
from ankahi.correct import backends
from ankahi.correct.backends import BackendError, MockBackend, get_backend, ollama_warmup
from ankahi.correct.prompt import build_messages, hypothesis_weights
from ankahi.correct.scoring import (
    AGREEMENT_MIN,
    SUPPORT_MIN,
    ValidationError,
    agreement,
    asr_quality,
    blend,
    script_ok,
    support,
    validate_reply,
)
from ankahi.timing import timed
from ankahi.types import ASRResult, Correction

log = logging.getLogger("ankahi.correct")

CONFIRM_THRESHOLD = 0.6
FALLBACK_MAX_CONF = 0.3
MOCK_MAX_CONF = 0.3

__all__ = ["correct", "correct_batch", "warmup", "CONFIRM_THRESHOLD", "backends"]


def warmup(backend: str = "ollama") -> bool:
    """Pre-load the local model (call once at server start / before a batch). Never raises."""
    return ollama_warmup() if backend == "ollama" else True


def _fallback(asr: ASRResult, weights: list[float], reason: str) -> dict:
    log.warning("correction fallback_top1: %s", reason)
    top = asr.hypotheses[0]
    agree = agreement(top.text, asr)
    conf = min(FALLBACK_MAX_CONF, blend(0.0, agree, asr_quality(asr, weights), 1.0))
    return dict(
        sentence=top.text.strip(),
        confidence=round(conf, 4),
        mode="fallback_top1",
        source_rank=top.rank,
        needs_confirm=True,
        backend="none",
    )


# A hypothesis this improbable per the ASR (mean token log-prob; collapsed repetition loops are
# pushed below it by ankahi.asr.nbest.LOOP_PENALTY) is never spoken without the user confirming.
LOW_ASR_SCORE = -2.3  # = log(0.1)
VOCAB_MIN_RATIO = 0.75  # how close a word must be to a personal-vocabulary entry to take its spelling


def _sound_key(word: str) -> str:
    """Rough sound-alike key for romanised Indian names/words: ee/i, oo/u, aa/a, ph/f, w/v, doubled letters."""
    w = word.lower()
    if not w.isascii():
        return w
    for a, b in (("ee", "i"), ("oo", "u"), ("aa", "a"), ("ph", "f"), ("w", "v"), ("y", "i")):
        w = w.replace(a, b)
    return re.sub(r"(.)+", r"", w)


def _similar(a: str, b: str) -> float:
    raw = difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
    key = difflib.SequenceMatcher(None, _sound_key(a), _sound_key(b)).ratio()
    return max(raw, key)


def apply_vocab(sentence: str, vocab: list[str]) -> tuple[str, bool]:
    """Deterministically snap near-spellings to the user's personal vocabulary ("Mira" -> "Meera").

    The LLM is asked to use the vocabulary but doesn't always; names and medicines matter most, so
    enforce it here. Only single-word entries, words of 3+ letters, same first letter, ratio >= 0.75.
    """
    entries = [v.strip() for v in vocab if v.strip() and len(v.split()) == 1 and len(v.strip()) >= 3]
    if not entries:
        return sentence, False
    changed = False
    out = []
    for tok in sentence.split(" "):
        m = re.match(r"^(\W*)(\w[\w'ऀ-෿]*)(\W*)$", tok)
        if m and len(m.group(2)) >= 3:
            word = m.group(2)
            best = max(entries, key=lambda v: _similar(word, v))
            ratio = _similar(word, best)
            if word.lower() != best.lower() and ratio >= VOCAB_MIN_RATIO and word[0].lower() == best[0].lower():
                tok, changed = f"{m.group(1)}{best}{m.group(3)}", True
        out.append(tok)
    return " ".join(out), changed


def _correct(asr: ASRResult, history: list[str], vocab: list[str], backend: str) -> dict:
    hyps = asr.hypotheses
    weights = hypothesis_weights([h.score for h in hyps])
    be = get_backend(backend, hyps[0].text.strip())
    messages = build_messages(asr, history, vocab)
    try:
        reply = validate_reply(be.chat(messages))
    except BackendError as e:
        return _fallback(asr, weights, str(e))
    except ValidationError as e:
        return _fallback(asr, weights, f"invalid reply: {e.errors()[0].get('msg', e)}")

    sentence = reply.sentence
    if not script_ok(sentence, hyps[0].text, asr.lang):
        return _fallback(asr, weights, f"wrong script in reply: {sentence[:60]!r}")

    # Reconcile mode/source_rank with what was actually returned.
    norm = normalize(sentence, asr.lang)
    match = next((h for h in hyps if normalize(h.text, asr.lang) == norm), None)
    if match is not None:
        mode, source_rank, sentence = "select", match.rank, match.text.strip()
    else:
        mode, source_rank = "edit", None
    sentence, snapped = apply_vocab(sentence, vocab)
    if snapped:
        mode, source_rank = "edit", None

    agree = agreement(sentence, asr)
    supp = support(sentence, asr, history, vocab)
    conf = blend(reply.confidence, agree, asr_quality(asr, weights), supp)
    is_mock = isinstance(be, MockBackend)
    if is_mock:
        conf = min(conf, MOCK_MAX_CONF)
    chosen_score = match.score if match is not None else max(h.score for h in hyps)
    low_asr = chosen_score < LOW_ASR_SCORE
    needs_confirm = is_mock or conf < CONFIRM_THRESHOLD or agree < AGREEMENT_MIN or supp < SUPPORT_MIN or low_asr
    log.debug(
        "correct: mode=%s llm=%.2f agree=%.2f support=%.2f conf=%.2f", mode, reply.confidence, agree, supp, conf
    )
    return dict(
        sentence=sentence,
        confidence=round(conf, 4),
        mode=mode,
        source_rank=source_rank,
        needs_confirm=needs_confirm,
        backend=be.name,
    )


def correct(
    asr: ASRResult,
    history: list[str] | None = None,
    vocab: list[str] | None = None,
    backend: str = "ollama",
) -> Correction:
    """Turn an ASR n-best list into the intended sentence. Never raises for backend failures."""
    history = list(history or [])
    vocab = list(vocab or [])
    with timed("correct") as t:
        fields = _correct(asr, history, vocab, backend)
    return Correction(**fields, timing=t.timing)


def correct_batch(
    items: Iterable[ASRResult | tuple[ASRResult, list[str], list[str]]],
    backend: str = "ollama",
    max_workers: int = 1,
) -> list[Correction]:
    """Run correct() over many n-best lists (shared HTTP client, results in input order).

    Items are ASRResult or (ASRResult, history, vocab). max_workers > 1 only helps if Ollama is
    started with OLLAMA_NUM_PARALLEL > 1.
    """
    if backend == "ollama":
        warmup(backend)
    jobs = [(it, [], []) if isinstance(it, ASRResult) else it for it in items]
    if max_workers <= 1:
        return [correct(a, h, v, backend) for a, h, v in jobs]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda j: correct(j[0], j[1], j[2], backend), jobs))
