"""Voice-cloning TTS with mandatory consent.

Public API (AGENTS.md section 4); also voice_info(voice_id) -> dict with the UI "label":
    register_voice(user_id, ref_wav, ref_text, consent) -> voice_id
    speak(text, lang, voice_id) -> SpeakResult      (synthetic=True, 24 kHz WAV, base64)
    revoke_voice(voice_id)

Engines: hi/en -> Coqui XTTS v2 (a voice may opt in to IndicF5 for hi via register_voice(engine="indicf5")) (weights CPML: NON-COMMERCIAL only; accepted for a
non-commercial hackathon demo); ta -> AI4Bharat IndicF5 (gated on HF, MIT on the model card). IndicF5 cannot
share the main venv (f5_tts pins transformers<4.50, numpy<=1.26.4), so it runs as a persistent worker subprocess
under `.venv-indicf5` (see indicf5.py / indicf5_worker.py); if that venv or HF_TOKEN is missing, speak(..., "ta")
raises NotImplementedError. Only one engine is resident at a time.

Storage (gitignored): data/voices/<voice_id>/{ref.wav (24 kHz), ref.txt, meta.json,
xtts_latents.pt}. Consent is re-checked on every speak() call.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ankahi import config, consent as consent_store
from ankahi.timing import timed
from ankahi.types import ConsentRecord, Lang, SpeakResult

# XTTS v2 licence (CPML, non-commercial) accepted for the non-commercial hackathon demo.
os.environ.setdefault("COQUI_TOS_AGREED", "1")

VOICES_DIR = consent_store.VOICES_DIR
XTTS_DIR = config.MODELS / "tts" / "xtts_v2"
XTTS_REPO = "tts-hub/XTTS-v2"  # mirror used by coqui-tts 0.28 for xtts_v2
OUT_SR = 24000
STORE_SR = 24000
MIN_REF_S, MAX_REF_S = 6.0, 30.0
INDICF5_MAX_REF_S = 15.0  # f5_tts clips longer references to 15 s but not their transcript -> garbled output
SYNTHETIC_LABEL = "SYNTHETIC SPEECH: AI-generated voice clone (Ankahi)"

ENGINE_FOR: dict[str, str] = {"hi": "xtts_v2", "en": "xtts_v2", "ta": "indicf5"}

_lock = threading.RLock()
_engine: dict = {"name": None, "obj": None}
last_worker_info: dict = {}  # IndicF5 worker stats of the most recent ta synthesis (synth_ms, peak_vram_mb, ...)
_latents: dict[str, tuple] = {}  # voice_id -> (gpt_cond_latent, speaker_embedding) on device

__all__ = ["register_voice", "speak", "revoke_voice", "voice_info", "decode_wav", "unload", "ENGINE_FOR", "SYNTHETIC_LABEL"]


# ------------------------------------------------------------------ helpers


def _device() -> str:
    import torch

    return config.DEVICE if (config.DEVICE != "cuda" or torch.cuda.is_available()) else "cpu"


def _voice_dir(voice_id: str) -> Path:
    return VOICES_DIR / consent_store.check_id(voice_id, "voice_id")


def _meta(voice_id: str) -> dict:
    p = _voice_dir(voice_id) / "meta.json"
    if not p.exists():
        raise KeyError(f"unknown or revoked voice_id: {voice_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_ref(ref_wav, sr: int | None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    if isinstance(ref_wav, (str, Path)):
        y, file_sr = sf.read(str(ref_wav), dtype="float32", always_2d=False)
        sr = file_sr
    elif isinstance(ref_wav, tuple):
        y, sr = ref_wav
    else:
        y, sr = ref_wav, sr or 16000  # backend default: 16 kHz mono float32
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
    return y, int(sr)


def _wav_bytes(y: np.ndarray, sr: int, engine: str, voice_id: str | None) -> bytes:
    """16-bit PCM WAV with a LIST/INFO chunk marking the audio as synthetic."""
    import soundfile as sf

    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=1, format="WAV", subtype="PCM_16") as f:
        f.title = "SYNTHETIC"
        f.comment = f"{SYNTHETIC_LABEL}; engine={engine}; voice_id={voice_id}"
        f.software = f"Ankahi TTS ({engine})"
        f.date = datetime.now(timezone.utc).isoformat(timespec="seconds")
        f.write(np.clip(y, -1.0, 1.0))
    return buf.getvalue()


def decode_wav(result: SpeakResult) -> tuple[np.ndarray, int]:
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(base64.b64decode(result.wav_b64)), dtype="float32")
    return y, sr


def _require_consent(user_id: str, consent: ConsentRecord | None = None) -> None:
    if not consent_store.is_valid(user_id, consent):
        raise PermissionError(
            f"No valid voice-cloning consent for user {user_id!r} (missing, revoked, or not for this user)."
        )


def _forget_voice(voice_id: str) -> None:
    with _lock:
        _latents.pop(voice_id, None)


def _forget_user(user_id: str) -> None:
    """Drop in-memory latents for voices of a revoked user (called by consent.revoke)."""
    with _lock:
        for vid in list(_latents):
            if not (_voice_dir(vid) / "meta.json").exists():
                _latents.pop(vid, None)


# ------------------------------------------------------------------ engines


def unload() -> None:
    """Free the resident TTS engine and cached latents (VRAM)."""
    with _lock:
        if _engine["obj"] is not None:
            if _engine["name"] == "indicf5":
                _engine["obj"].shutdown()  # IndicF5 worker subprocess: exit and free its VRAM
            _engine["obj"] = None
            _engine["name"] = None
            _latents.clear()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def _ensure_xtts_weights() -> None:
    if (XTTS_DIR / "model.pth").exists() and (XTTS_DIR / "config.json").exists():
        return
    from huggingface_hub import snapshot_download

    # local_dir avoids HF cache symlinks (WinError 1314 without Developer Mode)
    snapshot_download(XTTS_REPO, ignore_patterns=["samples/*", "dvae.pth"], local_dir=str(XTTS_DIR))


def _six_shim() -> None:
    """coqui-tts 0.28 imports `six` (only six.string_types) without declaring it as a dependency.
    If it is not installed, register a minimal stand-in instead of changing the lockfile."""
    import sys

    try:
        import six  # noqa: F401
    except ImportError:
        import types

        mod = types.ModuleType("six")
        mod.string_types = (str,)
        sys.modules["six"] = mod


def _sf_load_audio(audiopath, sampling_rate):
    """Drop-in for TTS.tts.models.xtts.load_audio using soundfile + librosa (no torchcodec)."""
    import librosa
    import soundfile as sf
    import torch

    y, sr = sf.read(str(audiopath), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != sampling_rate:
        y = librosa.resample(y, orig_sr=sr, target_sr=sampling_rate)
    return torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0).clip_(-1, 1)


def _get_engine(name: str):
    """Return the loaded engine `name`, unloading any other engine first."""
    with _lock:
        if _engine["name"] == name:
            return _engine["obj"]
        unload()
        if name == "xtts_v2":
            _six_shim()
            import TTS.tts.models.xtts as _xtts_mod
            from TTS.api import TTS

            # torchaudio>=2.9 load() goes through torchcodec, which needs FFmpeg *shared* DLLs
            # (the winget ffmpeg is a static build). Our refs are WAV, so read with soundfile.
            _xtts_mod.load_audio = _sf_load_audio

            _ensure_xtts_weights()
            obj = TTS(model_path=str(XTTS_DIR), config_path=str(XTTS_DIR / "config.json"), progress_bar=False)
            obj = obj.to(_device())
        elif name == "indicf5":
            obj = _load_indicf5()
        else:
            raise ValueError(name)
        _engine.update(name=name, obj=obj)
        return obj


def _load_indicf5():
    """The IndicF5 'engine' is a client for the worker subprocess in .venv-indicf5 (started lazily, reused)."""
    from ankahi.tts.indicf5 import IndicF5Client

    client = IndicF5Client()
    client.check_available()  # NotImplementedError with install instructions if the venv / token is missing
    return client


def _xtts_latents(voice_id: str):
    """Conditioning latents: memory cache -> data/voices/<id>/xtts_latents.pt -> compute."""
    import torch

    with _lock:
        if voice_id in _latents:
            return _latents[voice_id]
        tts = _get_engine("xtts_v2")
        model = tts.synthesizer.tts_model
        p = _voice_dir(voice_id) / "xtts_latents.pt"
        if p.exists():
            d = torch.load(p, map_location="cpu", weights_only=True)
            gpt, spk = d["gpt_cond_latent"], d["speaker_embedding"]
        else:
            gpt, spk = model.get_conditioning_latents(audio_path=[str(_voice_dir(voice_id) / "ref.wav")])
            torch.save({"gpt_cond_latent": gpt.cpu(), "speaker_embedding": spk.cpu()}, p)
        lat = (gpt.to(model.device), spk.to(model.device))
        _latents[voice_id] = lat
        return lat


# ------------------------------------------------------------------ public API


def register_voice(
    user_id: str,
    ref_wav,
    ref_text: str,
    consent: ConsentRecord | None,
    *,
    sr: int | None = None,
    precompute: bool = True,
    for_langs: tuple[str, ...] | None = None,
    engine: str | None = None,
) -> str:
    """Store a consented reference voice and return its voice_id.

    `ref_wav`: path, 16 kHz mono float array (or pass `sr`), or (array, sr).
    Raises PermissionError unless a stored, unrevoked consent record for `user_id` exists and
    `consent` matches it; ValueError if the speech is not 6-30 s long.
    `for_langs` (optional) says which languages the voice will speak: "ta" requires `ref_text` (IndicF5 needs the
    exact transcript) and a reference of at most 15 s; a voice for "ta" only skips the XTTS latent precompute.
    `engine` (optional, default None = the language default in ENGINE_FOR) lets a voice opt in to IndicF5 for Hindi:
    `engine="indicf5", for_langs=("hi",)` stores the preference in the voice's meta.json and then needs the same
    things as Tamil (exact `ref_text`, reference of at most 15 s) and skips the XTTS precompute. It goes through the
    same consent checks as every other voice, and speak() re-checks consent on every call. Normal hi voices
    (engine=None) keep using XTTS v2. Only hi may be switched this way (en stays XTTS; ta is always IndicF5).
    """
    import librosa
    import soundfile as sf

    consent_store.check_id(user_id, "user_id")
    if consent is None:
        raise PermissionError("register_voice requires a consent record")
    _require_consent(user_id, consent)
    for_langs = tuple(for_langs) if for_langs is not None else None
    if engine is not None:
        if engine not in ("xtts_v2", "indicf5"):
            raise ValueError(f"unknown engine {engine!r}")
        if engine == "indicf5" and (not for_langs or any(lg not in ("hi", "ta") for lg in for_langs)):
            raise ValueError('engine="indicf5" needs for_langs within ("hi", "ta")')
        if engine == "xtts_v2" and for_langs and "ta" in for_langs:
            raise ValueError("Tamil is IndicF5 only")
    indicf5_langs = ("ta",) if engine != "indicf5" else tuple(for_langs or ())
    if for_langs is not None:
        bad = [lg for lg in for_langs if lg not in ENGINE_FOR]
        if bad:
            raise ValueError(f"unsupported lang(s) {bad!r}")
        if any(lg in indicf5_langs for lg in for_langs) and not (ref_text and ref_text.strip()):
            raise ValueError("a Tamil / IndicF5 voice needs the exact transcript of the reference clip (ref_text)")

    y, in_sr = _load_ref(ref_wav, sr)
    if not np.isfinite(y).all():
        raise ValueError("reference audio contains NaN/inf")
    y, _ = librosa.effects.trim(y, top_db=40)
    dur = len(y) / in_sr
    if not (MIN_REF_S <= dur <= MAX_REF_S):
        raise ValueError(f"reference speech must be {MIN_REF_S:.0f}-{MAX_REF_S:.0f} s, got {dur:.1f} s")
    if for_langs and any(lg in indicf5_langs for lg in for_langs) and dur > INDICF5_MAX_REF_S:
        raise ValueError(f"a Tamil / IndicF5 reference must be at most {INDICF5_MAX_REF_S:.0f} s, got {dur:.1f} s")
    if in_sr != STORE_SR:
        y = librosa.resample(y, orig_sr=in_sr, target_sr=STORE_SR)
    peak = float(np.max(np.abs(y))) or 1.0
    y = (y / peak * 0.95).astype(np.float32)

    voice_id = f"v_{uuid.uuid4().hex[:12]}"
    d = _voice_dir(voice_id)
    d.mkdir(parents=True, exist_ok=False)
    sf.write(d / "ref.wav", y, STORE_SR, subtype="PCM_16")
    (d / "ref.txt").write_text(ref_text or "", encoding="utf-8")
    (d / "meta.json").write_text(
        json.dumps(
            {
                "voice_id": voice_id,
                "user_id": user_id,
                "voice_owner_name": consent.voice_owner_name,
                "speaker_is_user": consent.speaker_is_user,
                "consent_granted_at": consent.granted_at.isoformat(),
                "consent_given_by": consent.consent_given_by,
                "relationship": consent.relationship,
                "label": consent.label,
                "synthetic": True,
                "ref_duration_s": round(dur, 2),
                "for_langs": list(for_langs) if for_langs is not None else None,
                "engine": engine,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    xtts_langs = [lg for lg in (for_langs or ("hi", "en")) if lg in ("hi", "en") and not (lg == "hi" and engine == "indicf5")]
    if precompute and xtts_langs:
        try:
            _xtts_latents(voice_id)
        except Exception:
            # registration must not leave half-written voices behind
            import shutil

            shutil.rmtree(d, ignore_errors=True)
            raise
    return voice_id


def speak(
    text: str, lang: Lang, voice_id: str, *, seed: int | None = None, temperature: float = 0.7, verify_lang: bool = False
) -> SpeakResult:
    """Synthesize `text` in the registered voice. Consent is re-checked on every call.

    `verify_lang` (default off: it adds a Whisper pass, ~0.2-1 s): run the language-ID check on the output and
    retry up to 3 more times with other seeds (and temperature 0.5 for hi) if it speaks the wrong language.
    If every attempt fails, the last result is returned (never silently: a warning is logged).
    """
    if verify_lang:
        return _speak_verified(text, lang, voice_id, seed=seed, temperature=temperature)
    return _speak_once(text, lang, voice_id, seed=seed, temperature=temperature)


def _speak_verified(text, lang, voice_id, *, seed, temperature) -> SpeakResult:
    import logging

    from ankahi.tts import langcheck

    base = 0 if seed is None else seed
    res = None
    for attempt in range(4):
        temp = 0.5 if (lang == "hi" and attempt >= 2) else temperature
        res = _speak_once(text, lang, voice_id, seed=base + attempt * 7919 if (seed is not None or attempt) else None,
                          temperature=temp)
        y, sr = decode_wav(res)
        if langcheck.check(y, sr, lang):
            return res
    logging.getLogger(__name__).warning("language check failed 4x for lang=%s voice=%s", lang, voice_id)
    return res


def _speak_once(text: str, lang: Lang, voice_id: str, *, seed: int | None = None, temperature: float = 0.7) -> SpeakResult:
    if not text or not text.strip():
        raise ValueError("text is empty")
    if lang not in ENGINE_FOR:
        raise ValueError(f"unsupported lang {lang!r}")
    try:
        meta = _meta(voice_id)
    except KeyError as e:
        raise PermissionError(str(e)) from e
    _require_consent(meta["user_id"])
    engine = ENGINE_FOR[lang]
    if lang == "hi" and meta.get("engine") == "indicf5":  # voice registered for IndicF5 Hindi (consent-checked above)
        engine = "indicf5"

    if engine == "xtts_v2":
        import torch

        gpt, spk = _xtts_latents(voice_id)
        model = _get_engine("xtts_v2").synthesizer.tts_model
        if lang == "hi":
            # A trailing danda makes XTTS drift into English in ~50% of seeds on some sentences
            # (probe, 30 Nov: 4/8 wrong -> 1/8 without it); a full stop is spoken the same way.
            text = text.replace("।", " ").strip() or text
        if seed is not None:
            torch.manual_seed(seed)
        with timed("tts") as t, torch.inference_mode():
            out = model.inference(
                text.strip(), lang, gpt, spk, temperature=temperature, enable_text_splitting=len(text) > 150
            )
            wav = out["wav"]
            wav = wav.cpu().numpy() if hasattr(wav, "cpu") else np.asarray(wav)
        sr = OUT_SR
    else:
        d = _voice_dir(voice_id)
        ref_text = (d / "ref.txt").read_text(encoding="utf-8").strip() if (d / "ref.txt").exists() else ""
        if not ref_text:
            raise ValueError("IndicF5 needs the reference transcript (ref_text) given at registration")
        if float(meta.get("ref_duration_s", 0)) > INDICF5_MAX_REF_S:
            raise ValueError(f"IndicF5 needs a reference of at most {INDICF5_MAX_REF_S:.0f} s (matching its transcript)")
        client = _get_engine("indicf5")  # starts the worker and loads the model (not timed)
        client.ensure_loaded()
        _require_consent(meta["user_id"])  # re-check right before the reference path is handed to the worker
        if not (d / "ref.wav").exists():
            raise PermissionError(f"unknown or revoked voice_id: {voice_id}")
        with timed("tts") as t:
            wav, sr, info = client.synth(text.strip(), str(d / "ref.wav"), ref_text)
        last_worker_info.clear()
        last_worker_info.update(info)

    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    data = _wav_bytes(wav, sr, engine, voice_id)
    return SpeakResult(
        wav_b64=base64.b64encode(data).decode("ascii"),
        sample_rate=sr,
        engine=engine,
        voice_id=voice_id,
        synthetic=True,
        timing=t.timing,
    )


def revoke_voice(voice_id: str) -> bool:
    """Delete ONE voice: its reference audio, transcript, cached XTTS latents and IndicF5 reference.

    Other voices of the same user and the user's consent record are left alone (use
    ankahi.consent.revoke(user_id) to withdraw consent and delete everything). Idempotent.
    """
    consent_store.delete_voice(voice_id)
    _forget_voice(voice_id)
    return True


def voice_info(voice_id: str) -> dict:
    """Public metadata of a voice for the UI: label (who / relationship / consent by), engine, synthetic."""
    m = _meta(voice_id)
    return {k: m.get(k) for k in ("voice_id", "voice_owner_name", "speaker_is_user", "consent_given_by",
                                  "relationship", "label", "engine", "for_langs")} | {"synthetic": True}
