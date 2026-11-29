"""M3 tests: consent enforcement, synthetic labelling, similarity sanity, XTTS smoke (GPU),
Tamil path through a fake IndicF5 worker (protocol, consent, crash/timeout handling; no GPU) and a real IndicF5 smoke (GPU).

Consent / voice storage is redirected to a tmp dir so real data/consent and data/voices are untouched.
Uses only PUBLIC test voices (data/public_voices, from scripts/tts_fetch_voices.py) or synthetic signals.
"""

import ast
import base64
import io
import json
import sys
from datetime import datetime, timezone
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
TA_REF = PV / "ta_fleurs_ref.wav"
TA_IMP = PV / "ta_fleurs_imp_f.wav"
INDICF5_PY = ROOT / ".venv-indicf5" / "Scripts" / "python.exe"

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_indicf5 = pytest.mark.skipif(
    not (INDICF5_PY.exists() and TA_REF.exists() and TA_IMP.exists() and config.HF_TOKEN),
    reason="needs .venv-indicf5, HF_TOKEN and scripts/tts_fetch_ta_voices.py",
)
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
    assert consent.get("alice").revoked_at is None  # revoking ONE voice leaves the consent record alone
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


def test_revoke_voice_removes_only_that_voice():
    ra = _grant("alice")
    v1 = tts.register_voice("alice", _speechlike(seed=1), "x", ra, precompute=False)
    v2 = tts.register_voice("alice", _speechlike(seed=2), "x", ra, precompute=False)
    for v in (v1, v2):
        (consent.VOICES_DIR / v / "xtts_latents.pt").write_bytes(b"fake embedding")
    assert tts.revoke_voice(v1) is True
    assert not (consent.VOICES_DIR / v1).exists()
    assert (consent.VOICES_DIR / v2 / "ref.wav").exists() and (consent.VOICES_DIR / v2 / "xtts_latents.pt").exists()
    assert consent.is_valid("alice") and consent.voices_of("alice") == [v2]
    assert tts.revoke_voice(v1) is True  # idempotent
    # revoking the user's consent still removes everything that is left
    consent.revoke("alice")
    assert not (consent.VOICES_DIR / v2).exists()


def test_consent_source_rules():
    from pydantic import ValidationError

    from ankahi.types import ConsentRecord

    now = datetime.now(timezone.utc)
    base = dict(user_id="u", purpose="p", granted_at=now)
    own = ConsentRecord(voice_owner_name="Alice", speaker_is_user=True, **base)
    assert own.consent_given_by == "self" and "Alice" in own.label
    with pytest.raises(ValidationError):  # someone else's voice, consent only "self"
        ConsentRecord(voice_owner_name="Mum", speaker_is_user=False, **base)
    with pytest.raises(ValidationError):  # own voice cannot be 'guardian' consent
        ConsentRecord(voice_owner_name="Alice", speaker_is_user=True, consent_given_by="guardian", **base)
    with pytest.raises(ValidationError):  # owner name required
        ConsentRecord(voice_owner_name="  ", speaker_is_user=False, consent_given_by="guardian", **base)
    g = ConsentRecord(voice_owner_name="Asha", speaker_is_user=False, consent_given_by="guardian",
                      relationship="mother", **base)
    assert g.label == "Voice of Asha (mother), consent by guardian"
    o = ConsentRecord(voice_owner_name="Ravi", speaker_is_user=False, consent_given_by="voice_owner", **base)
    assert o.label == "Voice of Ravi, consent by the voice owner"
    # legacy JSON (no new fields) for the user's own voice still loads
    legacy = '{"user_id":"u","voice_owner_name":"A","speaker_is_user":true,"purpose":"p","granted_at":"2026-01-01T00:00:00Z"}'
    assert ConsentRecord.model_validate_json(legacy).consent_given_by == "self"
    with pytest.raises(ValueError):
        consent.grant("mum_user", "Mum", False, "speak with mum's voice")  # default consent_given_by=self


def test_third_party_voice_label_in_metadata():
    rec = consent.grant("alice", "Asha", False, "speak in my mother's voice",
                        consent_given_by="guardian", relationship="mother")
    vid = tts.register_voice("alice", _speechlike(), "x", rec, precompute=False)
    meta = json.loads((consent.VOICES_DIR / vid / "meta.json").read_text(encoding="utf-8"))
    assert meta["label"] == "Voice of Asha (mother), consent by guardian"
    assert meta["consent_given_by"] == "guardian" and meta["synthetic"] is True
    assert tts.voice_info(vid)["label"] == meta["label"] and consent.voice_label(vid) == meta["label"]
    # a stored record by a different consenter does not validate a supplied one
    forged = rec.model_copy(update={"consent_given_by": "voice_owner"})
    assert not consent.is_valid("alice", forged)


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

    rec = consent.grant("smoke_lj", "LJSpeech reader (public domain)", False, "test voice, public licence",
                        consent_given_by="voice_owner", relationship="public dataset speaker (CC-BY / public-domain licence)")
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


# ------------------------------------------------------------------ Tamil via a FAKE IndicF5 worker (CPU, no model)

FAKE_WORKER = r'''
import base64, json, math, os, struct, sys, time
LOG, MARK = sys.argv[1], sys.argv[2]


def log(**kw):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), **kw}, ensure_ascii=False) + "\n")


def send(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "shutdown":
        send({"id": req["id"], "ok": True})
        break
    if op in ("load", "ping"):
        log(op=op)
        print("noise on stdout that is not protocol")
        send({"id": req["id"], "ok": True, "load_ms": 1.0, "device": "fake"})
        continue
    text = req["text"]
    log(op=op, text=text, ref=req["ref_audio_path"], ref_text=req["ref_text"], ref_exists=os.path.exists(req["ref_audio_path"]))
    if text == "CRASH" and not os.path.exists(MARK):
        open(MARK, "w").close()
        os._exit(3)
    if text == "HANG":
        time.sleep(60)
    if text == "ERR":
        send({"id": req["id"], "ok": False, "error": "ValueError: boom"})
        continue
    n = 24000 // 2
    pcm = struct.pack("<%dh" % n, *[int(8000 * math.sin(2 * math.pi * 220 * i / 24000)) for i in range(n)])
    send({"id": req["id"], "ok": True, "sr": 24000, "pcm16_b64": base64.b64encode(pcm).decode(),
          "synth_ms": 1.0, "audio_s": 0.5, "peak_vram_mb": 1.0})
'''


@pytest.fixture
def fake_ta(tmp_path, monkeypatch):
    from ankahi.tts import indicf5

    script, log, mark = tmp_path / "fake_worker.py", tmp_path / "worker.log", tmp_path / "crashed"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    client = indicf5.IndicF5Client(cmd=[sys.executable, str(script), str(log), str(mark)])
    monkeypatch.setattr(tts, "_load_indicf5", lambda: (client.check_available(), client)[1])
    tts.unload()
    yield client, log
    tts.unload()  # shuts the fake worker down


def _log(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _ta_voice(user="alice"):
    rec = _grant(user)
    return tts.register_voice(user, _speechlike(10.0), "வணக்கம் உலகம்", rec, for_langs=("ta",))


def test_ta_fake_worker_speak_protocol_and_label(fake_ta):
    client, log = fake_ta
    vid = _ta_voice()
    # a Tamil-only voice must not precompute XTTS latents (no XTTS load)
    assert not (consent.VOICES_DIR / vid / "xtts_latents.pt").exists()
    r1 = tts.speak("எனக்கு தண்ணீர் வேண்டும்.", "ta", vid)
    r2 = tts.speak("நன்றி", "ta", vid)
    for r in (r1, r2):
        assert r.synthetic is True and r.engine == "indicf5" and r.sample_rate == 24000 and r.voice_id == vid
        assert r.timing.stage == "tts" and r.timing.ms > 0
        y, sr = tts.decode_wav(r)
        assert sr == 24000 and len(y) == 12000
        with sf.SoundFile(io.BytesIO(base64.b64decode(r.wav_b64))) as f:
            assert f.title == "SYNTHETIC" and "indicf5" in f.comment
    entries = _log(log)
    synth = [e for e in entries if e["op"] == "synth"]
    assert len(synth) == 2 and len({e["pid"] for e in entries}) == 1  # one persistent process
    assert [e["op"] for e in entries].count("load") == 1  # model loaded once
    assert synth[0]["ref_text"] == "வணக்கம் உலகம்" and synth[0]["ref_exists"]  # stored transcript + stored reference
    assert synth[0]["ref"].endswith("ref.wav") and vid in synth[0]["ref"]
    assert tts.last_worker_info["peak_vram_mb"] == 1.0


def test_ta_fake_worker_rechecks_consent_every_call(fake_ta):
    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    n = len([e for e in _log(log) if e["op"] == "synth"])
    # revoke the record without touching files: the very next call must be refused before the worker is asked
    p = consent.CONSENT_DIR / "alice.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["revoked_at"] = "2026-01-01T00:00:00Z"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PermissionError):
        tts.speak("இரண்டு", "ta", vid)
    assert len([e for e in _log(log) if e["op"] == "synth"]) == n


def test_ta_fake_worker_revoke_deletes_reference_and_blocks(fake_ta):
    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    tts.revoke_voice(vid)
    assert not (consent.VOICES_DIR / vid).exists()
    with pytest.raises(PermissionError):
        tts.speak("இரண்டு", "ta", vid)
    assert len([e for e in _log(log) if e["op"] == "synth"]) == 1


def test_ta_registration_requires_transcript_and_short_ref():
    rec = _grant("alice")
    for blank in ("", "   "):
        with pytest.raises(ValueError):
            tts.register_voice("alice", _speechlike(8.0), blank, rec, for_langs=("ta",), precompute=False)
    with pytest.raises(ValueError):  # f5_tts would clip the audio but not the transcript
        tts.register_voice("alice", _speechlike(20.0), "வணக்கம்", rec, for_langs=("ta",), precompute=False)
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(8.0), "x", rec, for_langs=("xx",), precompute=False)
    assert not consent.VOICES_DIR.exists() or not any(consent.VOICES_DIR.iterdir())
    # a voice registered without a transcript cannot speak Tamil
    vid = tts.register_voice("alice", _speechlike(8.0), "", rec, precompute=False)
    with pytest.raises(ValueError, match="transcript"):
        tts.speak("வணக்கம்", "ta", vid)


# ---- Hindi via IndicF5 (opt-in per voice; default hi stays XTTS)


def _hi_voice(user="alice", dur=10.0):
    rec = _grant(user)
    return tts.register_voice(user, _speechlike(dur), "नमस्ते दुनिया", rec, for_langs=("hi",), engine="indicf5")


def test_hi_indicf5_voice_routes_to_indicf5_and_stores_engine(fake_ta):
    client, log = fake_ta
    vid = _hi_voice()
    d = consent.VOICES_DIR / vid
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["engine"] == "indicf5"
    assert not (d / "xtts_latents.pt").exists()  # no XTTS load at registration
    r = tts.speak("मुझे पानी चाहिए।", "hi", vid)
    assert r.synthetic is True and r.engine == "indicf5" and r.voice_id == vid
    with sf.SoundFile(io.BytesIO(base64.b64decode(r.wav_b64))) as f:
        assert f.title == "SYNTHETIC" and "indicf5" in f.comment
    synth = [e for e in _log(log) if e["op"] == "synth"]
    assert len(synth) == 1 and synth[0]["ref_text"] == "नमस्ते दुनिया" and synth[0]["text"] == "मुझे पानी चाहिए।"
    assert synth[0]["ref_exists"] and vid in synth[0]["ref"]


def test_default_hi_and_ta_routing_unchanged():
    assert tts.ENGINE_FOR == {"hi": "xtts_v2", "en": "xtts_v2", "ta": "indicf5"}
    rec = _grant("alice")
    vid = tts.register_voice("alice", _speechlike(), "x", rec, precompute=False)
    assert json.loads((consent.VOICES_DIR / vid / "meta.json").read_text(encoding="utf-8"))["engine"] is None


def test_hi_indicf5_voice_en_still_xtts(fake_ta, monkeypatch):
    client, log = fake_ta
    vid = _hi_voice()
    monkeypatch.setattr(tts, "_xtts_latents", lambda v: (_ for _ in ()).throw(RuntimeError("xtts-selected")))
    with pytest.raises(RuntimeError, match="xtts-selected"):  # en must still go to the XTTS branch
        tts.speak("hello", "en", vid)
    assert not [e for e in _log(log) if e["op"] == "synth"]


def test_hi_indicf5_consent_enforced_on_register_and_every_call(fake_ta):
    client, log = fake_ta
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(8.0), "नमस्ते", None, for_langs=("hi",), engine="indicf5")
    assert not consent.VOICES_DIR.exists() or not any(consent.VOICES_DIR.iterdir())
    rec = _grant("alice")
    consent.revoke("alice")
    with pytest.raises(PermissionError):
        tts.register_voice("alice", _speechlike(8.0), "नमस्ते", rec, for_langs=("hi",), engine="indicf5")
    rec = _grant("bob", owner="Bob")
    vid = tts.register_voice("bob", _speechlike(8.0), "नमस्ते", rec, for_langs=("hi",), engine="indicf5")
    tts.speak("एक", "hi", vid)
    p = consent.CONSENT_DIR / "bob.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["revoked_at"] = "2026-01-01T00:00:00Z"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PermissionError):
        tts.speak("दो", "hi", vid)
    assert len([e for e in _log(log) if e["op"] == "synth"]) == 1


def test_hi_indicf5_revoke_deletes_reference(fake_ta):
    client, log = fake_ta
    vid = _hi_voice()
    tts.speak("एक", "hi", vid)
    tts.revoke_voice(vid)
    assert not (consent.VOICES_DIR / vid).exists()
    with pytest.raises(PermissionError):
        tts.speak("दो", "hi", vid)


def test_hi_indicf5_registration_requires_transcript_short_ref_and_valid_engine():
    rec = _grant("alice")
    for blank in ("", "  "):
        with pytest.raises(ValueError):
            tts.register_voice("alice", _speechlike(8.0), blank, rec, for_langs=("hi",), engine="indicf5", precompute=False)
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(20.0), "नमस्ते", rec, for_langs=("hi",), engine="indicf5", precompute=False)
    with pytest.raises(ValueError):  # engine switch is only for hi/ta
        tts.register_voice("alice", _speechlike(8.0), "x", rec, for_langs=("en",), engine="indicf5", precompute=False)
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(8.0), "x", rec, engine="indicf5", precompute=False)
    with pytest.raises(ValueError):
        tts.register_voice("alice", _speechlike(8.0), "x", rec, for_langs=("hi",), engine="nope", precompute=False)
    assert not consent.VOICES_DIR.exists() or not any(consent.VOICES_DIR.iterdir())


def test_ta_worker_crash_restarts_and_retries(fake_ta):
    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    pid1 = _log(log)[-1]["pid"]
    r = tts.speak("CRASH", "ta", vid)  # worker dies mid-request once; client restarts, reloads and retries
    assert r.engine == "indicf5" and client.restarts == 1
    assert _log(log)[-1]["pid"] != pid1
    assert tts.speak("மூன்று", "ta", vid).synthetic is True


def test_ta_worker_timeout_kills_worker_then_recovers(fake_ta, monkeypatch):
    from ankahi.tts import indicf5

    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    monkeypatch.setattr(indicf5, "SYNTH_TIMEOUT_S", 1.5)
    with pytest.raises(TimeoutError):
        tts.speak("HANG", "ta", vid)
    assert client._proc is None  # killed
    monkeypatch.setattr(indicf5, "SYNTH_TIMEOUT_S", 30.0)
    assert tts.speak("நான்கு", "ta", vid).synthetic is True  # lazily restarted


def test_ta_worker_reported_error_keeps_worker(fake_ta):
    from ankahi.tts.indicf5 import WorkerError

    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    pid = _log(log)[-1]["pid"]
    with pytest.raises(WorkerError, match="boom"):
        tts.speak("ERR", "ta", vid)
    assert tts.speak("இரண்டு", "ta", vid).synthetic is True
    assert _log(log)[-1]["pid"] == pid and client.restarts == 0


def test_unload_stops_the_ta_worker(fake_ta):
    client, log = fake_ta
    vid = _ta_voice()
    tts.speak("ஒன்று", "ta", vid)
    assert client._proc is not None and client._proc.poll() is None
    tts.unload()
    assert client._proc is None


def test_ta_unavailable_without_venv_is_clear(monkeypatch, tmp_path):
    from ankahi.tts import indicf5

    monkeypatch.setattr(indicf5, "WORKER_PY", tmp_path / "no_such_python.exe")
    monkeypatch.setattr(config, "HF_TOKEN", "dummy")
    tts.unload()
    rec = _grant("alice")
    vid = tts.register_voice("alice", _speechlike(), "வணக்கம்", rec, precompute=False)
    with pytest.raises(NotImplementedError, match=r"IndicF5.*\.venv-indicf5"):
        tts.speak("வணக்கம்", "ta", vid)
    tts.unload()


def test_indicf5_worker_stays_free_of_main_package_imports():
    tree = ast.parse((ROOT / "ankahi" / "tts" / "indicf5_worker.py").read_text(encoding="utf-8"))
    top = {n.names[0].name.split(".")[0] for n in tree.body if isinstance(n, ast.Import)}
    top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= {"__future__", "atexit", "base64", "json", "os", "shutil", "sys", "tempfile", "time", "traceback", "pathlib"}


# ------------------------------------------------------------------ real IndicF5 smoke (GPU, separate venv)


@gpu
@needs_indicf5
def test_indicf5_real_tamil_clone_smoke():
    from ankahi.tts.similarity import similarity

    meta = json.loads((PV / "ta_fleurs_ref.json").read_text(encoding="utf-8"))
    rec = consent.grant("smoke_ta", f"FLEURS ta_in speaker ({meta['fleurs_audio_file']})", False, "test voice, public licence",
                        consent_given_by="voice_owner", relationship="public dataset speaker (CC-BY / public-domain licence)")
    vid = tts.register_voice("smoke_ta", TA_REF, meta["ref_text"], rec, for_langs=("ta",))
    try:
        r = tts.speak("எனக்கு தண்ணீர் வேண்டும்.", "ta", vid)
        assert r.synthetic is True and r.engine == "indicf5" and r.sample_rate == 24000
        y, sr = tts.decode_wav(r)
        assert sr == 24000 and 1.0 < len(y) / sr < 15
        with sf.SoundFile(io.BytesIO(base64.b64decode(r.wav_b64))) as f:
            assert f.title == "SYNTHETIC"
        own, imp = similarity(TA_REF, (y, sr)), similarity(TA_IMP, (y, sr))
        assert own > 0.5 and own > imp + 0.2
    finally:
        tts.revoke_voice(vid)
        tts.unload()
    assert not (consent.VOICES_DIR / vid).exists()
    with pytest.raises(PermissionError):
        tts.speak("வணக்கம்", "ta", vid)
