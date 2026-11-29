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
import os
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from ankahi import config
from ankahi.asr.guard import is_filler
from ankahi.asr.metrics import normalize
from ankahi.correct import backends
from ankahi.correct.backends import BackendError, MockBackend, get_backend, ollama_warmup
from ankahi.correct.prompt import (
    DEFAULT_PROMPT_VERSION,
    LOW_WORD_CONF,
    PICK_VERSIONS,
    build_messages,
    hypothesis_weights,
    schema_for,
)
from ankahi.correct.scoring import (
    SUPPORT_MIN,
    ValidationError,
    agreement,
    asr_quality,
    blend,
    edit_ok,
    protected_ok,
    script_ok,
    support,
    validate_pick,
    validate_reply,
)
from ankahi.timing import timed
from ankahi.types import ASRResult, Correction

log = logging.getLogger("ankahi.correct")

CONFIRM_THRESHOLD = 0.6  # legacy: no longer part of needs_confirm (LLM self-report is poorly calibrated)
# Skip the LLM when the n-best strongly agree (docs/correction-notes.md, 29 Nov; logs/correct_tune.json).
SKIP_AGREEMENT = 0.85  # score-weighted CER agreement of top-1 with the list; 0.80 already lost WER on the real clips
SKIP_MIN_SCORE = -0.5  # top-1 mean token log-prob floor; loop-collapsed hypotheses sit below -3
# Confirm when the (output's) agreement with the n-best is below this; picked by 5-fold/LOO CV on 60 real clips.
CONFIRM_AGREEMENT = 0.6
FALLBACK_MAX_CONF = 0.3
MOCK_MAX_CONF = 0.3

__all__ = ["correct", "should_skip", "correct_batch", "warmup", "top_candidates", "CONFIRM_THRESHOLD", "backends"]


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


_SIBILANT = str.maketrans("शष", "सस")


def _sound_key(word: str) -> str:
    """Rough sound-alike key for romanised Indian names/words: ee/i, oo/u, aa/a, ph/f, w/v, doubled letters."""
    w = word.lower()
    if not w.isascii():
        return w.translate(_SIBILANT)  # Devanagari स/श/ष are routinely confused by speakers and ASR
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
    enforce it here. Words of 3+ letters, same first letter (स/श/ष count as one), ratio >= 0.75.
    """
    # Single words, plus the individual words of multi-word entries ("डॉक्टर शर्मा" -> "शर्मा").
    entries = list(dict.fromkeys(w for v in vocab for w in v.split() if len(w) >= 3))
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
            if word.lower() != best.lower() and ratio >= VOCAB_MIN_RATIO and word[0].lower().translate(_SIBILANT) == best[0].lower().translate(_SIBILANT):
                tok, changed = f"{m.group(1)}{best}{m.group(3)}", True
        out.append(tok)
    return " ".join(out), changed


def didnt_catch(asr: ASRResult) -> bool:
    """True when there is nothing to correct: the ASR flagged no speech / unreliable-empty, or its top-1 is empty
    or only a filler ("uh-huh", "hmm", hallucinated "Thank you for watching"). Also covers ASRResults built
    elsewhere (the Sarvam fallback), so a filler can never be passed on as a confident transcript."""
    top = asr.hypotheses[0].text
    return asr.no_speech or is_filler(top, asr.lang)


def _didnt_catch(asr: ASRResult) -> dict:
    log.info("didn't catch that (reject_reason=%s, no_speech_prob=%s)", asr.reject_reason, asr.no_speech_prob)
    return dict(sentence="", confidence=0.0, mode="fallback_top1", source_rank=None, needs_confirm=True, backend="none", no_speech=True)


def should_skip(asr: ASRResult) -> bool:
    """True when the n-best strongly agree and top-1 decoded cleanly: the LLM adds latency, not accuracy.

    Never for a no-speech / unreliable result or a filler top-1 (the guard's absolute rule)."""
    if not asr.reliable or didnt_catch(asr):
        return False
    top = asr.hypotheses[0]
    if top.score < SKIP_MIN_SCORE or top.score < LOW_ASR_SCORE:  # includes loop-collapsed (penalised) tops
        return False
    return agreement(top.text, asr) >= SKIP_AGREEMENT


def _skip(asr: ASRResult, vocab: list[str], history: list[str], weights: list[float]) -> dict:
    top = asr.hypotheses[0]
    sentence, snapped = apply_vocab(top.text.strip(), vocab)
    agree = agreement(sentence, asr)
    supp = support(sentence, asr, history, vocab)
    conf = blend(agree, agree, asr_quality(asr, weights), supp)
    needs = agree < CONFIRM_AGREEMENT or supp < SUPPORT_MIN or top.score < LOW_ASR_SCORE
    return dict(
        sentence=sentence,
        confidence=round(conf, 4),
        mode="edit" if snapped else "select",
        source_rank=None if snapped else top.rank,
        needs_confirm=needs,
        backend="skip",
    )


CLOUD_RETRY = os.getenv("ANKAHI_CLOUD_RETRY", "1") != "0"


def _correct(asr: ASRResult, history: list[str], vocab: list[str], backend: str, prompt_version: str, skip: bool = True) -> dict:
    if didnt_catch(asr):
        return _didnt_catch(asr)
    hyps = asr.hypotheses
    weights = hypothesis_weights([h.score for h in hyps])
    be = get_backend(backend, hyps[0].text.strip())
    # A mock backend (no key) means "not a real run": never skip, so the mock's must-confirm holds.
    if skip and not isinstance(be, MockBackend) and should_skip(asr):
        return _skip(asr, vocab, history, weights)
    be.schema = schema_for(prompt_version)
    messages = build_messages(asr, history, vocab, prompt_version)
    chosen = None  # v2: the hypothesis the LLM pointed at
    try:
        raw = be.chat(messages)
        if prompt_version in PICK_VERSIONS and "choice" in raw:
            pick = validate_pick(raw, len(hyps))
            chosen = hyps[pick.choice]
            sentence, llm_conf = chosen.text.strip(), pick.confidence
            if pick.edit and edit_ok(pick.edit, chosen.text, asr.lang):
                if prompt_version == "v3" and not protected_ok(pick.edit, chosen, asr.lang, LOW_WORD_CONF):
                    log.info("v3 guard: edit changed a high-confidence word, keeping %r (edit %r)", sentence[:60], pick.edit[:60])
                else:
                    sentence = pick.edit
            elif pick.edit:
                log.info("minimal-edit guard rejected %r (chosen %r)", pick.edit[:60], sentence[:60])
        else:  # v1 shape (also accepted under v2 so older canned/mock replies keep working)
            reply = validate_reply(raw)
            sentence, llm_conf = reply.sentence, reply.confidence
    except BackendError as e:
        # Local Gemma unreachable/timed out: retry once in the cloud (transcript TEXT only, never audio)
        # before giving up to top-1. Disable with ANKAHI_CLOUD_RETRY=0 for fully-offline/private use.
        if backend == "ollama" and CLOUD_RETRY and config.OPENAI_API_KEY:
            log.warning("ollama failed (%s); retrying with openai", e)
            return _correct(asr, history, vocab, "openai", prompt_version, skip=False)
        return _fallback(asr, weights, str(e))
    except ValueError as e:  # pydantic.ValidationError is a ValueError
        msg = e.errors()[0].get("msg", e) if isinstance(e, ValidationError) else e
        return _fallback(asr, weights, f"invalid reply: {msg}")

    if not script_ok(sentence, hyps[0].text, asr.lang):
        return _fallback(asr, weights, f"wrong script in reply: {sentence[:60]!r}")

    # Reconcile mode/source_rank with what was actually returned.
    norm = normalize(sentence, asr.lang)
    # LLM moved off top-1; taking the user's vocabulary spelling is not an "edit" worth confirming.
    edited = norm != normalize(apply_vocab(hyps[0].text.strip(), vocab)[0], asr.lang)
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
    conf = blend(llm_conf, agree, asr_quality(asr, weights), supp)
    is_mock = isinstance(be, MockBackend)
    if is_mock:
        conf = min(conf, MOCK_MAX_CONF)
    if match is not None:
        chosen_score = match.score
    else:
        chosen_score = chosen.score if chosen is not None else max(h.score for h in hyps)
    low_asr = chosen_score < LOW_ASR_SCORE
    # Agreement is the main signal; the LLM's self-confidence only feeds `confidence`.
    needs_confirm = is_mock or agree < CONFIRM_AGREEMENT or supp < SUPPORT_MIN or low_asr or edited
    log.debug(
        "correct: mode=%s llm=%.2f agree=%.2f support=%.2f conf=%.2f", mode, llm_conf, agree, supp, conf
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
    backend: str | None = None,
    prompt_version: str | None = None,
    skip: bool = True,
) -> Correction:
    """Turn an ASR n-best list into the intended sentence. Never raises for backend failures.

    backend: "ollama" | "sarvam" | "openai"; None = per-language default (config.corrector_backend(asr.lang), env CORRECTOR_BACKEND_HI/EN/TA, else ollama).
    prompt_version: None = config.corrector_prompt(asr.lang) (env CORRECTOR_PROMPT_HI, else v2); "v2h" = Hinglish-aware Hindi; "v2" (constrained pick), "v3" (v2 + word-confidence marks; low-confidence words only editable) or "v1".
    skip: when the n-best strongly agree (should_skip) return top-1 with no LLM call (backend "skip").
    """
    history = list(history or [])
    vocab = list(vocab or [])
    backend = backend or config.corrector_backend(asr.lang)
    prompt_version = prompt_version or config.corrector_prompt(asr.lang)
    with timed("correct") as t:
        fields = _correct(asr, history, vocab, backend, prompt_version, skip)
        if not fields.get("no_speech"):
            if is_filler(fields["sentence"], asr.lang):  # e.g. the LLM echoed a filler: never speak it
                fields = _didnt_catch(asr)
            elif not asr.reliable:  # the model's own top-1 was rejected: a promoted beam always needs a confirm
                fields["needs_confirm"] = True
    return Correction(**fields, timing=t.timing)


def correct_batch(
    items: Iterable[ASRResult | tuple[ASRResult, list[str], list[str]]],
    backend: str | None = None,
    max_workers: int = 1,
    prompt_version: str | None = None,
) -> list[Correction]:
    """Run correct() over many n-best lists (shared HTTP client, results in input order).

    Items are ASRResult or (ASRResult, history, vocab). max_workers > 1 only helps if Ollama is
    started with OLLAMA_NUM_PARALLEL > 1.
    """
    if backend in (None, "ollama"):
        warmup("ollama")
    jobs = [(it, [], []) if isinstance(it, ASRResult) else it for it in items]
    if max_workers <= 1:
        return [correct(a, h, v, backend, prompt_version) for a, h, v in jobs]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda j: correct(j[0], j[1], j[2], backend, prompt_version), jobs))


def top_candidates(asr: ASRResult, correction: Correction, k: int = 3) -> list[str]:
    """Up to k distinct sentences for the patient-pick UI.

    The corrector's sentence first, then the highest-scoring other hypotheses, de-duplicated on
    normalised text (case, punctuation, script-specific variants collapse via asr.metrics.normalize).
    """
    out: list[str] = []
    seen: set[str] = set()
    ranked = sorted(asr.hypotheses, key=lambda h: h.score, reverse=True)  # stable: ties keep rank order
    for text in [correction.sentence] + [h.text for h in ranked]:
        text = text.strip()
        key = normalize(text, asr.lang)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= k:
            break
    return out
