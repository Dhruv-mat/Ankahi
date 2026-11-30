"""Thin, lazily-imported wrappers around the public stage functions (AGENTS.md section 4).

Everything heavy (torch, Whisper, XTTS) is imported on first use, so the server starts fast and
tests can monkeypatch these names without a GPU.
"""

from __future__ import annotations

import importlib
import logging
import sys

import numpy as np

from ankahi.types import ASRResult, ConsentRecord, Correction, SpeakResult

log = logging.getLogger("ankahi.api")


class StageUnavailable(RuntimeError):
    """A stage module is missing or failed to import (HTTP 503)."""


def _import(name: str):
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa: BLE001 - ImportError, missing deps, half-written module
        raise StageUnavailable(f"{name} unavailable: {type(e).__name__}: {e}") from e


def _tts():
    mod = _import("ankahi.tts")
    for fn in ("register_voice", "speak", "revoke_voice"):
        if not callable(getattr(mod, fn, None)):
            raise StageUnavailable(f"ankahi.tts.{fn} not implemented yet")
    return mod


# ---------------------------------------------------------------- local pipeline


def transcribe(
    audio: np.ndarray, lang: str, user_id: str | None = None, context: str | None = None, vocab: list[str] | None = None
) -> ASRResult:
    """`context` = the last spoken turn, `vocab` = personal words: both only bias the decoder prompt."""
    return _import("ankahi.asr").transcribe(audio, lang, user_id=user_id, context=context, vocab=vocab)


def correct(asr: ASRResult, history: list[str], vocab: list[str], backend: str | None = None) -> Correction:
    return _import("ankahi.correct").correct(asr, history, vocab, backend=backend)


def candidates(asr: ASRResult, correction: Correction, k: int = 3) -> list[str]:
    """Patient-pick list: the corrector's sentence first, then the best other hypotheses."""
    try:
        return list(_import("ankahi.correct").top_candidates(asr, correction, k=k))
    except Exception:  # never fail an utterance over the pick list
        return [correction.sentence]


def should_skip(asr: ASRResult) -> bool:
    """True when the ASR is confident enough to answer without the corrector (reliable, n-best agree, clean decode)."""
    return bool(_import("ankahi.correct").should_skip(asr))


_banks: dict = {}


def has_phrase_bank(user_id: str | None = None) -> bool:
    """Cheap on-disk check (same lookup as phrase_match): does this user (or the shared root) have an enrolled bank?"""
    try:
        from ankahi.match import bank as bank_mod

        root = bank_mod.ROOT
        if user_id and (root / user_id / "meta.json").exists():
            return True
        return (root / "meta.json").exists()
    except Exception:  # noqa: BLE001
        return False


def phrase_match(
    audio: np.ndarray, user_id: str | None = None, video_path: str | None = None, k: int = 3,
    asr_logprob: float | None = None, no_speech_prob: float | None = None,
) -> tuple[list[dict], int]:
    """Audio(-visual) phrase-bank hits for this take: ([{phrase_id, text, score, audio, visual, w_v, ...}], bank size).

    ([], 0) when the user has no enrolled bank (checked on disk before anything heavy loads) or matching
    fails: a take is never lost because of the bank. Bank root: data/phrasebank_index/<user_id>/ if present,
    else the shared data/phrasebank_index/ (ANKAHI_PHRASEBANK_DIR)."""
    try:
        from ankahi.match import bank as bank_mod

        root = bank_mod.ROOT
        user_root = root / user_id if user_id else None
        use = user_root if user_root is not None and (user_root / "meta.json").exists() else root
        if not (use / "meta.json").exists():
            return [], 0
        bank = _banks.get(str(use))
        if bank is None:
            bank = _banks[str(use)] = bank_mod.PhraseBank(use)
        if not bank.examples:
            return [], 0
        hits = bank.match(audio, 16000, video_path, k, asr_logprob=asr_logprob, no_speech_prob=no_speech_prob)
        return [{"phrase_id": pid, "text": text, "score": score, **per} for pid, text, score, per in hits], len(bank.phrases)
    except Exception as e:  # noqa: BLE001 - never fail an utterance over the phrase bank
        log.warning("phrase-bank match failed: %s: %s", type(e).__name__, e)
        return [], 0


def warmup() -> bool:
    try:
        ok = bool(_import("ankahi.correct").warmup())
        log.info("correction warmup: %s", "ok" if ok else "failed (Ollama unreachable?)")
        return ok
    except Exception as e:  # noqa: BLE001 - warmup must never crash the server
        log.warning("correction warmup error: %s", e)
        return False


def tts_available() -> bool:
    try:
        _tts()
        return True
    except StageUnavailable:
        return False


def speak(text: str, lang: str, voice_id: str) -> SpeakResult:
    return _tts().speak(text, lang, voice_id)


def register_voice(user_id: str, ref_wav: np.ndarray, sr: int, ref_text: str, consent: ConsentRecord) -> str:
    # (array, sr) tuple form is part of register_voice's documented ref_wav input
    return _tts().register_voice(user_id, (ref_wav, sr), ref_text, consent)


def revoke_voice(voice_id: str) -> bool:
    _tts().revoke_voice(voice_id)
    return True


def grant_consent(consent: ConsentRecord) -> ConsentRecord:
    """Persist the consent given on the consent screen (ankahi.consent store)."""
    store = _import("ankahi.consent")
    return store.grant(
        consent.user_id,
        consent.voice_owner_name,
        consent.speaker_is_user,
        consent.purpose,
        granted_at=consent.granted_at,
        consent_given_by=consent.consent_given_by,
        relationship=consent.relationship,
    )


def voices_of(user_id: str) -> list[str]:
    try:
        return list(_import("ankahi.consent").voices_of(user_id))
    except (StageUnavailable, ValueError):
        return []


# ---------------------------------------------------------------- fallback pipeline


def fallback_stt(audio: np.ndarray, lang: str) -> tuple[ASRResult, bool]:
    return _import("ankahi.fallback").stt(audio, lang)


def fallback_tts(text: str, lang: str) -> tuple[SpeakResult, bool]:
    return _import("ankahi.fallback").tts(text, lang)


def fallback_mocked() -> dict[str, bool]:
    return _import("ankahi.fallback").mocked()


def voice_info(voice_id: str) -> dict:
    return _import("ankahi.tts").voice_info(voice_id)


# ---------------------------------------------------------------- status


def models_loaded() -> dict:
    """What is resident right now, without importing anything heavy."""
    out: dict = {"asr": None, "tts": None}
    # The warmup thread may be mid-import: the module can be in sys.modules but not yet initialised.
    current = getattr(sys.modules.get("ankahi.asr.models"), "current", None)
    if current is not None:
        cur = current()
        out["asr"] = cur.spec.model_id if cur is not None else None
    tts = sys.modules.get("ankahi.tts")
    if tts is not None:
        out["tts"] = (getattr(tts, "_engine", None) or {}).get("name")
    return out
