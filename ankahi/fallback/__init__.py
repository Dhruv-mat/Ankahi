"""Cloud fallback (desktop off): Sarvam STT top-1 -> correction (backend="sarvam") -> Sarvam TTS
stock voice. No voice cloning in this mode.

With SARVAM_API_KEY empty every Sarvam call is replaced by a mock, and results say so:
- mock STT: one hypothesis "[mock] fallback transcript"
- mock TTS: a short generated tone WAV (engine "sarvam_stock")
Callers (the API) put `mock: true` in their response when any component was mocked.
"""

from __future__ import annotations

import base64
import io

import numpy as np

from ankahi import config
from ankahi.fallback import sarvam
from ankahi.timing import timed
from ankahi.types import ASRResult, Hypothesis, SpeakResult

MOCK_TRANSCRIPT = "[mock] fallback transcript"

__all__ = ["stt", "tts", "mocked", "MOCK_TRANSCRIPT"]


def _key() -> str:
    return config.SARVAM_API_KEY


def mocked() -> dict[str, bool]:
    """Which fallback components run as mocks (no API key -> all of them)."""
    m = not _key()
    return {"stt": m, "correct": m, "tts": m}


def stt(audio: np.ndarray, lang: str, sr: int = 16000) -> tuple[ASRResult, bool]:
    """16 kHz mono float32 -> ASRResult with a single hypothesis. Returns (result, is_mock)."""
    from ankahi.api.audio import to_wav_bytes

    key = _key()
    with timed("asr") as t:
        if key:
            text = sarvam.stt(to_wav_bytes(audio, sr), lang, key)
        else:
            text = MOCK_TRANSCRIPT
    model_id = f"sarvam/{sarvam.STT_MODEL}" if key else "mock/sarvam-stt"
    res = ASRResult(
        lang=lang,
        hypotheses=[Hypothesis(text=text or "", score=0.0, rank=0)],
        model_id=model_id,
        adapter_id=None,
        timing=t.timing,
    )
    return res, not key


def _tone_wav(seconds: float = 0.6, sr: int = 22050, freq: float = 440.0) -> bytes:
    import soundfile as sf

    n = int(seconds * sr)
    tt = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, np.minimum(tt, tt[::-1]) / 0.05)  # 50 ms fade in/out
    y = (0.2 * np.sin(2 * np.pi * freq * tt) * env).astype(np.float32)
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=1, format="WAV", subtype="PCM_16") as f:
        f.title = "SYNTHETIC"
        f.comment = "SYNTHETIC SPEECH: mock Sarvam stock voice (tone placeholder, Ankahi fallback)"
        f.write(y)
    return buf.getvalue()


def tts(text: str, lang: str) -> tuple[SpeakResult, bool]:
    """Stock-voice synthesis (never a clone). Returns (result, is_mock)."""
    if not text or not text.strip():
        raise ValueError("text is empty")
    key = _key()
    with timed("tts") as t:
        if key:
            data, sr = sarvam.tts(text.strip(), lang, key)
        else:
            data, sr = _tone_wav(), 22050
    return (
        SpeakResult(
            wav_b64=base64.b64encode(data).decode("ascii"),
            sample_rate=sr,
            engine="sarvam_stock",
            voice_id=None,
            synthetic=True,
            timing=t.timing,
        ),
        not key,
    )
