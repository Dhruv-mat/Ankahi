"""API tests. Heavy stages are monkeypatched, so these run without a GPU, Ollama or XTTS.

The last test is a real end-to-end run (GPU + Ollama), skipped when either is unavailable.
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ankahi import config
from ankahi.api import main, stages, voices
from ankahi.types import ASRResult, Correction, Hypothesis, SpeakResult, Timing

REAL_CORRECT = stages.correct


def wav_bytes(seconds: float, sr: int = 16000, freq: float = 220.0) -> bytes:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2 * np.pi * freq * t), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def fake_asr(audio, lang, user_id=None, context=None, vocab=None):
    assert audio.dtype == np.float32 and audio.ndim == 1
    return ASRResult(
        lang=lang,
        hypotheses=[Hypothesis(text="I want water", score=-0.2, rank=0),
                    Hypothesis(text="I want waiter", score=-0.6, rank=1)],
        model_id="fake",
        timing=Timing(stage="asr", ms=5.0),
    )


def make_correct(needs_confirm: bool, conf: float = 0.9):
    def fake(asr, history, vocab, backend="ollama"):
        return Correction(sentence=asr.hypotheses[0].text, confidence=conf, mode="select", source_rank=0,
                          needs_confirm=needs_confirm, backend="ollama", timing=Timing(stage="correct", ms=3.0))
    return fake


def fake_speak(text, lang, voice_id):
    return SpeakResult(wav_b64=base64.b64encode(wav_bytes(0.2, 24000)).decode(), sample_rate=24000,
                       engine="xtts_v2", voice_id=voice_id, timing=Timing(stage="tts", ms=7.0))


def consent_json(user_id="u1", **kw) -> str:
    rec = {"user_id": user_id, "voice_owner_name": "Dhruv", "speaker_is_user": True,
           "purpose": "speak on my behalf in Ankahi", "granted_at": datetime.now(timezone.utc).isoformat()}
    rec.update(kw)
    return json.dumps(rec)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("ANKAHI_MODE", "local")
    monkeypatch.delenv("ANKAHI_API_TOKEN", raising=False)  # .env may set one; auth tests set it explicitly
    monkeypatch.setattr(main, "TIMINGS_LOG", tmp_path / "api_timings.jsonl")
    monkeypatch.setattr(stages, "transcribe", fake_asr)
    monkeypatch.setattr(stages, "correct", make_correct(False))
    monkeypatch.setattr(stages, "speak", fake_speak)
    monkeypatch.setattr(stages, "tts_available", lambda: True)
    monkeypatch.setattr(voices, "_by_user", {})
    return TestClient(main.app)


def post_utt(client, data: bytes, headers=None, **params):
    return client.post(
        "/api/v1/utterance",
        params=params,
        headers=headers or {},
        files={"audio": ("clip.wav", data, "audio/wav")},
        data={"lang": "en", "user_id": "u1", "history": json.dumps(["hello"])},
    )


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    j = r.json()
    assert j["mode"] == "local" and "models_loaded" in j and j["mock"] is False


def test_utterance_happy_path(client, tmp_path):
    voices.set_voice("u1", "v_test")
    r = post_utt(client, wav_bytes(2.0))
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["asr"]["hypotheses"][0]["text"] == "I want water"
    assert j["correction"]["sentence"] == "I want water"
    assert j["candidates"][0] == "I want water" and 1 <= len(j["candidates"]) <= 3
    assert j["speech"]["synthetic"] is True and j["speech"]["voice_id"] == "v_test"
    stages_seen = [t["stage"] for t in j["timings"]]
    assert stages_seen == ["decode", "asr", "correct", "tts", "total"]
    line = json.loads((tmp_path / "api_timings.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert line["endpoint"] == "utterance" and "total" in line["timings"]


def test_utterance_no_voice_gives_null_speech(client):
    j = post_utt(client, wav_bytes(1.0)).json()
    assert j["speech"] is None and j["speech_status"] == "no_voice"


def test_needs_confirm_speech_null_then_speak(client, monkeypatch):
    monkeypatch.setattr(stages, "correct", make_correct(True, 0.4))
    voices.set_voice("u1", "v_test")
    j = post_utt(client, wav_bytes(1.0)).json()
    assert j["correction"]["needs_confirm"] is True
    assert j["speech"] is None and j["speech_status"] == "needs_confirm"
    assert "tts" not in [t["stage"] for t in j["timings"]]
    r = client.post("/api/v1/speak", json={"text": "I want water", "lang": "en", "voice_id": "v_test"})
    assert r.status_code == 200 and r.json()["engine"] == "xtts_v2" and r.json()["synthetic"] is True


def test_speak_tts_unavailable_503(client, monkeypatch):
    def broken(*a, **k):
        raise stages.StageUnavailable("ankahi.tts not ready")
    monkeypatch.setattr(stages, "speak", broken)
    r = client.post("/api/v1/speak", json={"text": "hi", "lang": "en", "voice_id": "v_test"})
    assert r.status_code == 503


def test_audio_over_30s_rejected(client):
    r = post_utt(client, wav_bytes(31.5))
    assert r.status_code == 413


def test_bad_audio_and_lang(client):
    assert post_utt(client, b"not audio at all").status_code == 400
    r = client.post("/api/v1/utterance", files={"audio": ("a.wav", wav_bytes(1.0), "audio/wav")},
                    data={"lang": "fr"})
    assert r.status_code == 400


def test_voices_refuses_without_consent(client, monkeypatch):
    called = []
    monkeypatch.setattr(stages, "register_voice", lambda *a, **k: called.append(1) or "v_x")
    ref = {"reference": ("ref.wav", wav_bytes(12.0, 24000), "audio/wav")}
    r = client.post("/api/v1/voices", files=ref, data={"ref_text": "hello"})
    assert r.status_code == 400
    r = client.post("/api/v1/voices", files=ref, data={"ref_text": "hello", "consent": "{not json"})
    assert r.status_code == 400
    r = client.post("/api/v1/voices", files=ref,
                    data={"ref_text": "hello", "consent": consent_json(revoked_at=datetime.now(timezone.utc).isoformat())})
    assert r.status_code == 400
    assert not called


def test_voices_register_and_revoke(client, monkeypatch):
    granted, revoked = [], []
    monkeypatch.setattr(stages, "grant_consent", lambda rec: granted.append(rec) or rec)
    monkeypatch.setattr(stages, "register_voice", lambda uid, y, sr, text, rec: "v_abc")
    monkeypatch.setattr(stages, "revoke_voice", lambda vid: revoked.append(vid) or True)
    r = client.post("/api/v1/voices", files={"reference": ("ref.wav", wav_bytes(12.0, 24000), "audio/wav")},
                    data={"ref_text": "hello there", "consent": consent_json()})
    assert r.status_code == 200, r.text
    assert r.json() == {"voice_id": "v_abc"} and granted[0].user_id == "u1"
    assert voices.voice_for("u1") == "v_abc"
    r = client.delete("/api/v1/voices/v_abc")
    assert r.status_code == 200 and r.json() == {"revoked": True} and revoked == ["v_abc"]
    assert client.delete("/api/v1/voices/..%2F..").status_code in (400, 404)


def test_fallback_mode_with_mocks(client, monkeypatch):
    monkeypatch.setattr(config, "SARVAM_API_KEY", "")
    monkeypatch.setattr(stages, "correct", REAL_CORRECT)  # real correct(); backend "sarvam" -> mock

    h = client.get("/api/v1/health", params={"mode": "fallback"}).json()
    assert h["mode"] == "fallback" and h["mock"] is True and all(h["mocked"].values())

    r = post_utt(client, wav_bytes(2.0), mode="fallback")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["mode"] == "fallback" and j["mock"] is True
    assert j["asr"]["hypotheses"][0]["text"] == "[mock] fallback transcript"
    assert j["correction"]["backend"] in ("sarvam", "none") and j["correction"]["needs_confirm"] is True
    assert j["speech"] is None

    r = client.post("/api/v1/speak", headers={"X-Ankahi-Mode": "fallback"},
                    json={"text": "[mock] fallback transcript", "lang": "hi", "voice_id": None})
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["engine"] == "sarvam_stock" and s["mock"] is True and s["voice_id"] is None
    y, sr = sf.read(io.BytesIO(base64.b64decode(s["wav_b64"])))
    assert sr == 22050 and len(y) > 0

    assert client.post("/api/v1/voices", params={"mode": "fallback"},
                       data={"consent": consent_json()}).status_code == 409


# ---------------------------------------------------------------- optional real end-to-end


def _gpu_and_ollama() -> bool:
    try:
        import httpx
        import torch

        if not torch.cuda.is_available():
            return False
        from ankahi.correct.backends import client_url

        return httpx.get(client_url(config.OLLAMA_HOST) + "/api/tags", timeout=2).status_code == 200
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _gpu_and_ollama(), reason="needs CUDA + Ollama")
def test_real_end_to_end(tmp_path, monkeypatch):
    """Generated clip -> real Whisper -> real Gemma. Speech may be null (no registered voice)."""
    monkeypatch.setattr(main, "TIMINGS_LOG", tmp_path / "api_timings.jsonl")
    monkeypatch.delenv("ANKAHI_API_TOKEN", raising=False)
    c = TestClient(main.app)
    r = post_utt(c, wav_bytes(2.0))
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["asr"]["hypotheses"] and 0.0 <= j["correction"]["confidence"] <= 1.0
    assert [t["stage"] for t in j["timings"]][-1] == "total"


# --- public try mode: no PIN, invisible guardrails ---------------------------------

PUBLIC = {"CF-Connecting-IP": "203.0.113.5"}  # what a request through the tunnel looks like


def test_health_is_open_and_reports_public(client):
    j = client.get("/api/v1/health", headers=PUBLIC).json()
    assert j["public"] is True and "consented enrolment" in j["cloning_note"]
    assert client.get("/api/v1/health").json()["public"] is False  # the desktop itself


def test_public_cannot_enrol_delete_or_record_voices(client):
    assert client.post("/api/v1/voices", headers=PUBLIC).status_code == 403
    assert client.delete("/api/v1/voices/x", headers=PUBLIC).status_code == 403
    assert client.get("/api/v1/voices/x", headers=PUBLIC).status_code == 403
    assert client.get("/api/v1/record/status?lang=en&condition=normal", headers=PUBLIC).status_code == 403


def test_public_speech_never_uses_a_cloned_voice(client, monkeypatch):
    seen = {}

    def fake_speak(text, lang, voice_id):
        seen["vid"] = voice_id
        raise ValueError("stop here")

    monkeypatch.setattr(stages, "speak", fake_speak)
    client.post("/api/v1/speak", json={"text": "hi", "lang": "en", "voice_id": "v_owner", "user_id": "dhruv"}, headers=PUBLIC)
    assert seen.get("vid") != "v_owner"


def test_public_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main, "RATE_PER_MIN", 3)
    codes = [client.post("/api/v1/speak", json={"text": "", "lang": "en"}, headers=PUBLIC).status_code for _ in range(4)]
    assert codes[:3] == [400, 400, 400] and codes[3] == 429


def test_public_audio_cap(client):
    assert post_utt(client, wav_bytes(20.0), headers=PUBLIC).status_code == 413
    assert post_utt(client, wav_bytes(20.0)).status_code != 413  # the desktop owner is not capped


def test_fallback_provider_error_is_502(client, monkeypatch):
    from ankahi.fallback.sarvam import SarvamError

    def boom(*a, **k):
        raise SarvamError("upstream down")

    monkeypatch.setattr(stages, "fallback_stt", boom)
    monkeypatch.setattr(stages, "fallback_tts", boom)
    assert post_utt(client, wav_bytes(2.0), mode="fallback").status_code == 502
    r = client.post("/api/v1/speak", params={"mode": "fallback"}, json={"text": "hi", "lang": "en"})
    assert r.status_code == 502


def test_speak_without_voice_uses_stock_voice(client, monkeypatch):
    """Local mode, no registered voice: speak in the stock (non-cloned) voice instead of failing."""
    monkeypatch.setattr("ankahi.config.SARVAM_API_KEY", "")
    r = client.post("/api/v1/speak", json={"text": "I want water", "lang": "hi", "user_id": "nobody_here"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["engine"] == "sarvam_stock" and j["mock"] is True and j["wav_b64"]
