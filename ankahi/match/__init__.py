"""Phrase-bank matching (query-by-example, after Apple's "Latent Phrase Matching", Lea et al. 2023).

    from ankahi import match
    match.enroll("water", "I need some water, please.", "data/phrasebank/water/normal.wav", video_path=...)
    match.match(audio, 16000, video_path=None, k=3)
        -> [(phrase_id, text, fused_score, {"audio", "visual", "w_v", "q_a", "r_v", "match_ms"}), ...]

Audio = WavLM-base-plus middle-layer frames, visual = Auto-AVSR VSR encoder frames; each scored by
bank-centred mean-pool cosine and by symmetric subsequence DTW, z-scored over the bank and fused with
a visual weight that rises when audio quality is low and the mouth is visible (ankahi.match.fusion).
Bank on disk: data/phrasebank_index/ (gitignored). Notes: docs/match-notes.md.
"""

from __future__ import annotations

import threading

from ankahi.match.bank import DEFAULT_PARAMS, ROOT, PhraseBank
from ankahi.match.features import Feats
from ankahi.match.fusion import FusionParams

__all__ = ["enroll", "match", "get_bank", "reset", "PhraseBank", "Feats", "FusionParams", "DEFAULT_PARAMS"]

_bank: PhraseBank | None = None
_lock = threading.Lock()


def get_bank() -> PhraseBank:
    global _bank
    with _lock:
        if _bank is None:
            _bank = PhraseBank(ROOT)
    return _bank


def reset(bank: PhraseBank | None = None) -> None:
    """Swap the default bank (tests / switching user)."""
    global _bank
    with _lock:
        _bank = bank


def enroll(phrase_id: str, text: str, audio_path, video_path=None, **meta) -> Feats:
    return get_bank().enroll(phrase_id, text, audio_path, video_path, **meta)


def match(audio, sr: int = 16000, video_path=None, k: int = 3, **kw):
    return get_bank().match(audio, sr, video_path, k, **kw)
