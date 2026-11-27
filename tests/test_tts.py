"""M3 tests: consent enforcement, synthetic labelling, similarity sanity, XTTS smoke (GPU).

Consent / voice storage is redirected to a tmp dir so real data/consent and data/voices are untouched.
Uses only PUBLIC test voices (data/public_voices, from scripts/tts_fetch_voices.py) or synthetic signals.
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from pydantic import ValidationError

from ankahi import config, consent, tts
from ankahi.types import SpeakResult, Timing

ROOT = Path(__file__).resolve().parents[1]
PV = ROOT / "data" / "public_voices"
EN_REF = PV / "en_ljspeech.wav"
HI_REF = PV / "hi_fleurs.wav"

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_refs = pytest.mark.skipif(not (EN_REF.exists() and HI_REF.exists()), reason="run scripts/tts_fetch_voices.py")


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(consent, "CONSENT_DIR", tmp_path / "consent")
    monkeypatch.setattr(consent, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(tts, "VOICES_DIR", tmp_path / "voices")
    yield tmp_path


def _speechlike(seconds=8.0, sr=16000, seed=0):
    """Amplitude-modulated harmonic signal (not silence, so trimming keeps it)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.5 * t)
    y = sum(np.sin(2 * np.pi * k * np.cumsum(f0) / sr) / k for k in range(1, 6))
    y *= 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t) ** 2
    return (0.3 * y / np.abs(y).max() + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def _grant(user="alice", **kw):
    return consent.grant(user, kw.get("owner", "Alice"), kw.get("is_user", True), "speak on my behalf in Ankahi")


# ------------------------------------------------------------------ consent (CPU)


def test_no_consent_record_refused():
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(), "hello", None, precompute=False)
    # a ConsentRecord object that was never stored is not enough
    rec = _grant("alice")
    consent.CONSENT_DIR.joinpath("alice.json").unlink()
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(), "hello", rec, precompute=False)
    assert not consent.VOICES_DIR.exists() or not any(consent.VOICES_DIR.iterdir())


def test_consent_for_other_user_refused():
    rec_bob = _grant("bob", owner="Bob")
    _grant("alice")
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(), "hello", rec_bob, precompute=False)


def test_revoked_consent_refused():
    rec = _grant("alice")
    consent.revoke("alice")
    assert consent.get("alice").revoked_at is not None
    assert not consent.is_valid("alice")
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(), "hello", rec, precompute=False)


def test_register_then_revoke_deletes_files_and_blocks_speak():
    rec = _grant("alice")
    vid = tts.register_voice("alice", _speechlike(), "hello", rec, precompute=False)
    d = consent.VOICES_DIR / vid
    assert (d / "ref.wav").exists() and (d / "meta.json").exists()
    (d / "xtts_latents.pt").write_bytes(b"fake embedding")  # cached embedding must go too
    assert sf.info(str(d / "ref.wav")).samplerate == 24000
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["user_id"] == "alice"

    tts.revoke_voice(vid)
    assert not d.exists()
    assert consent.get("alice").revoked_at is not None
    with pytest.raises(PermissionError):
        tts.speak("hello", "en", vid)


def test_speak_rechecks_consent_every_call():
    rec = _grant("alice")
    vid = tts.register_voice("alice", _speechlike(), "hello", rec, precompute=False)
    # revoke the record without touching files: speak must still refuse (before loading any model)
    p = consent.CONSENT_DIR / "alice.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["revoked_at"] = "2026-01-01T00:00:00Z"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PermissionError):
        tts.speak("hello", "en", vid)


def test_revoke_user_deletes_all_their_voices_only():
    ra, rb = _grant("alice"), _grant("bob", owner="Bob")
    va = [tts.register_voice("alice", _speechlike(seed=i), "x", ra, precompute=False) for i in range(2)]
    vb = tts.register_voice("bob", _speechlike(seed=9), "x", rb, precompute=False)
    consent.revoke("alice")
    assert all(not (consent.VOICES_DIR / v).exists() for v in va)
    assert (consent.VOICES_DIR / vb).exists() and consent.is_valid("bob")


def test_reference_length_validated():
    rec = _grant("alice")
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(3.0), "x", rec, precompute=False)
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(31.0), "x", rec, precompute=False)


def test_ids_cannot_escape_data_dir():
    with pytest.raises(ValueError):
        consent.grant("../evil", "x", True, "p")
    with pytest.raises((ValueError, PermissionError)):
        tts.speak("hi", "en", "../../etc")


def test_tamil_without_indicf5_is_clear(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "")
    rec = _grant("alice")
    vid = tts.register_voice("alice", _speechlike(), "வணக்கம்", rec, precompute=False)
    with pytest.raises(NotImplementedError, match="IndicF5"):
        tts.speak("வணக்கம்", "ta", vid)


# ------------------------------------------------------------------ synthetic labelling (CPU)


def test_speakresult_always_synthetic():
    r = SpeakResult(wav_b64="", sample_rate=24000, engine="xtts_v2", timing=Timing(stage="tts", ms=1))
    assert r.synthetic is True
    with pytest.raises(ValidationError):
        SpeakResult(wav_b64="", sample_rate=24000, engine="xtts_v2", synthetic=False, timing=Timing(stage="tts", ms=1))


def test_wav_carries_synthetic_marker():
    data = tts._wav_bytes(np.zeros(2400, dtype=np.float32), 24000, "xtts_v2", "v_test")
    with sf.SoundFile(io.BytesIO(data)) as f:
        assert f.title == "SYNTHETIC"
        assert "SYNTHETIC" in f.comment and "v_test" in f.comment


# ------------------------------------------------------------------ similarity (CPU, ~80 MB model)


def test_similarity_same_clip_is_one():
    from ankahi.tts.similarity import similarity

    y = _speechlike(4.0)
    assert similarity(y, y) == pytest.approx(1.0, abs=1e-3)


@needs_refs
def test_similarity_real_voices():
    from ankahi.tts.similarity import similarity

    assert similarity(EN_REF, EN_REF) == pytest.approx(1.0, abs=1e-3)
    assert similarity(EN_REF, HI_REF) < 0.5  # two different public speakers
    # resampled copy of the same clip stays near 1
    y, sr = sf.read(str(EN_REF), dtype="float32")
    import librosa

    assert similarity(EN_REF, (librosa.resample(y, orig_sr=sr, target_sr=24000), 24000)) > 0.95


# ------------------------------------------------------------------ XTTS smoke (GPU)


@gpu
@needs_refs
def test_xtts_smoke_en_hi():
    from ankahi.tts.similarity import similarity

    rec = consent.grant("smoke_lj", "LJSpeech reader (public domain)", False, "test voice, public licence")
    vid = tts.register_voice("smoke_lj", EN_REF, "", rec)
    assert (consent.VOICES_DIR / vid / "xtts_latents.pt").exists()
    for text, lang in [("I need some water, please.", "en"), ("मुझे पानी चाहिए।", "hi")]:
        r = tts.speak(text, lang, vid, seed=0)
        assert r.synthetic is True and r.engine == "xtts_v2" and r.sample_rate == 24000
        assert r.timing.stage == "tts" and r.timing.ms > 0
        y, sr = tts.decode_wav(r)
        assert sr == 24000 and 0.5 < len(y) / sr < 20
        with sf.SoundFile(io.BytesIO(base64.b64decode(r.wav_b64))) as f:
            assert f.title == "SYNTHETIC"
        assert similarity(EN_REF, (y, sr)) > 0.2
    tts.revoke_voice(vid)
    assert not (consent.VOICES_DIR / vid).exists()
    with pytest.raises(PermissionError):
        tts.speak("hello", "en", vid)
    tts.unload()
