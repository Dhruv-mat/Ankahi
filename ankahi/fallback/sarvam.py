"""Sarvam AI HTTP clients (cloud fallback). UNTESTED against the live API: no key exists yet.

Per docs.sarvam.ai (checked 2026-11-27):
- STT: POST https://api.sarvam.ai/speech-to-text, multipart `file`, `model` (saaras:v4 default),
  `language_code` (hi-IN/en-IN/ta-IN/unknown), `mode` (transcribe). Response: {request_id,
  transcript, language_code, language_probability?}.
- TTS: POST https://api.sarvam.ai/text-to-speech, JSON {text (<=2500 chars), language_code,
  speaker, model (bulbul:v3), speech_sample_rate}. Response: {request_id, audios: [base64 wav]}.
Auth on both: header `api-subscription-key`. The key is read from the environment only.
"""

from __future__ import annotations

import base64
import os

import httpx

BASE_URL = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai")
STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "priya")  # stock voice, no cloning
TTS_SR = 22050
TIMEOUT = httpx.Timeout(30.0, connect=5.0)

LANG_CODE = {"hi": "hi-IN", "en": "en-IN", "ta": "ta-IN"}


class SarvamError(RuntimeError):
    pass


def _headers(api_key: str) -> dict:
    return {"api-subscription-key": api_key}


def stt(wav_bytes: bytes, lang: str, api_key: str) -> str:
    """Transcribe a WAV clip; returns the top-1 transcript (Sarvam returns no n-best)."""
    data = {"model": STT_MODEL, "language_code": LANG_CODE.get(lang, "unknown"), "mode": "transcribe"}
    files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
    try:
        r = httpx.post(f"{BASE_URL}/speech-to-text", headers=_headers(api_key), data=data, files=files, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        raise SarvamError(f"sarvam stt request failed: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise SarvamError(f"sarvam stt HTTP {r.status_code}: {r.text[:200]}")
    try:
        return str(r.json()["transcript"]).strip()
    except (KeyError, ValueError) as e:
        raise SarvamError(f"unexpected sarvam stt response: {r.text[:200]}") from e


def tts(text: str, lang: str, api_key: str) -> tuple[bytes, int]:
    """Synthesize with a Sarvam stock voice; returns (wav bytes, sample rate)."""
    body = {
        "text": text[:2500],
        "language_code": LANG_CODE.get(lang, "en-IN"),
        "speaker": TTS_SPEAKER,
        "model": TTS_MODEL,
        "speech_sample_rate": TTS_SR,
    }
    try:
        r = httpx.post(f"{BASE_URL}/text-to-speech", headers=_headers(api_key), json=body, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        raise SarvamError(f"sarvam tts request failed: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise SarvamError(f"sarvam tts HTTP {r.status_code}: {r.text[:200]}")
    try:
        audios = r.json()["audios"]
        return base64.b64decode(audios[0]), TTS_SR
    except (KeyError, IndexError, ValueError) as e:
        raise SarvamError(f"unexpected sarvam tts response: {r.text[:200]}") from e
