"""Router decision table (transcribe / phrase-bank match / correct all mocked) and the API tier field."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ankahi import router
from ankahi.api import main, stages
from ankahi.types import ASRResult, Correction, Hypothesis, Timing

AUDIO = np.zeros(16000, dtype=np.float32)


def asr_of(texts_scores, lang="en", **kw) -> ASRResult:
    return ASRResult(
        lang=lang, hypotheses=[Hypothesis(text=t, score=s, rank=i) for i, (t, s) in enumerate(texts_scores)],
        model_id="fake", timing=Timing(stage="asr", ms=1.0), **kw,
    )


CONFIDENT = asr_of([("I need some water", -0.1), ("I need some water.", -0.12)])
UNSURE = asr_of([("I need sum water", -0.9), ("send the nurse", -1.0), ("I knee some war", -1.4)])
NO_SPEECH = asr_of([("", -10.0)], no_speech=True, reliable=False, reject_reason="no_speech")
SILENCE = asr_of([("", -10.0)], no_speech=True, reliable=False, reject_reason="vad")


def corr(sentence, conf=0.9, confirm=False, no_speech=False, backend="ollama") -> Correction:
    return Correction(sentence=sentence, confidence=conf, mode="select", source_rank=None if no_speech else 0,
                      needs_confirm=confirm or no_speech, backend="none" if no_speech else backend,
                      timing=Timing(stage="correct", ms=2.0), no_speech=no_speech)


def hit(pid, text, score):
    return {"phrase_id": pid, "text": text, "score": score, "audio": score, "visual": None, "w_v": 0.0, "q_a": 0.8, "r_v": 0.0}


BANK_CLEAR = ([hit("a", "I need some water, please.", 3.1), hit("b", "Call the nurse.", 1.0), hit("c", "I am in pain.", 0.5)], 12)
BANK_WEAK = ([hit("a", "I need some water, please.", 1.2), hit("b", "Call the nurse.", 1.0)], 12)
BANK_TIED = ([hit("a", "I need some water, please.", 2.4), hit("b", "Call the nurse.", 2.3)], 12)
BANK_TINY = ([hit("a", "I need some water, please.", 3.1), hit("b", "Call the nurse.", 0.2)], 3)
NO_BANK = ([], 0)


@pytest.fixture
def mocks(monkeypatch):
    """Install mocked stages; returns a dict of call records."""
    calls = {"match": [], "correct": 0, "transcribe": []}

    def install(asr, bank, correction):
        def transcribe(audio, lang, user_id=None, context=None, vocab=None):
            calls["transcribe"].append((user_id, context, vocab))
            return asr

        def phrase_match(audio, user_id=None, video_path=None, k=3, asr_logprob=None, no_speech_prob=None):
            calls["match"].append((user_id, video_path, asr_logprob))
            return bank

        def correct(a, history, vocab, backend="ollama"):
            calls["correct"] += 1
            return correction

        monkeypatch.setattr(stages, "transcribe", transcribe)
        monkeypatch.setattr(stages, "phrase_match", phrase_match)
        monkeypatch.setattr(stages, "has_phrase_bank", lambda user_id=None: bank[1] > 0)
        monkeypatch.setattr(stages, "correct", correct)
        return calls

    return install


# ---- decision table ----------------------------------------------------------------------


def test_confident_asr_with_agreeing_bank_stays_tier_asr(mocks):
    calls = mocks(CONFIDENT, BANK_CLEAR, corr("I need some water", 0.95, backend="skip"))
    r = router.route(AUDIO, "en", user_id="u1", history=["hello"], vocab=["Meera"])
    assert r.tier == "asr" and r.match == []  # bank consulted, agrees ("... water" in "... water, please.")
    assert r.sentence == "I need some water" and not r.needs_confirm
    assert calls["transcribe"] == [("u1", "hello", ["Meera"])]  # personal-LoRA path: user_id passed through
    assert [t.stage for t in r.timings] == ["asr", "match", "correct"]


def test_confident_asr_without_bank_is_tier_asr(mocks):
    mocks(CONFIDENT, NO_BANK, corr("I need some water", 0.95, backend="skip"))
    r = router.route(AUDIO, "en", user_id="u1")
    assert r.tier == "asr" and r.match == [] and not r.needs_confirm


def test_confident_but_different_from_a_clear_bank_match_offers_the_phrase_and_confirms(mocks):
    bank = ([hit("b", "Call the nurse.", 3.1), hit("a", "I need some water, please.", 1.0), hit("c", "I am in pain.", 0.5)], 12)
    mocks(CONFIDENT, bank, corr("I need some water", 0.95, backend="skip"))
    r = router.route(AUDIO, "en", user_id="u1")
    assert r.tier == "asr+phrasebank" and r.needs_confirm
    assert r.sentence == "I need some water"  # never overridden silently
    assert r.candidates[:2] == ["I need some water", "Call the nurse."] and r.match


def test_unsure_asr_with_clear_bank_match_is_phrasebank_plus_correct(mocks):
    calls = mocks(UNSURE, BANK_CLEAR, corr("I need sum water", 0.5, confirm=True))
    r = router.route(AUDIO, "en", user_id="u1", video_path="/tmp/v.webm")
    assert r.tier == "phrasebank+correct"
    assert calls["match"] == [("u1", "/tmp/v.webm", -0.9)]
    assert r.sentence == "I need some water, please." and r.needs_confirm  # bank leads, user confirms
    assert [t.stage for t in r.timings] == ["asr", "match", "correct"]
    assert r.match[0]["phrase_id"] == "a"
    assert r.candidates[0] == "I need some water, please." and len(r.candidates) == 3
    assert len({c.lower() for c in r.candidates}) == 3  # deduplicated


def test_bank_and_corrector_agree_clears_confirmation(mocks):
    mocks(UNSURE, BANK_CLEAR, corr("I need some water please", 0.7))
    r = router.route(AUDIO, "en")
    assert r.tier == "phrasebank+correct" and not r.needs_confirm
    assert r.sentence == "I need some water, please."  # bank spelling
    assert r.confidence > 0.7


def test_confident_corrector_disagreeing_with_bank_keeps_corrector_but_confirms(mocks):
    mocks(UNSURE, BANK_CLEAR, corr("send the nurse", 0.9))
    r = router.route(AUDIO, "en")
    assert r.tier == "phrasebank+correct" and r.sentence == "send the nurse" and r.needs_confirm
    assert "I need some water, please." in r.candidates


@pytest.mark.parametrize("bank", [BANK_WEAK, BANK_TIED, BANK_TINY, NO_BANK], ids=["weak", "tied", "tiny-bank", "no-bank"])
def test_unclear_or_missing_bank_falls_back_to_corrector_only(mocks, bank):
    mocks(UNSURE, bank, corr("I need some water", 0.6, confirm=True))
    r = router.route(AUDIO, "en")
    assert r.tier == "correct" and r.sentence == "I need some water" and r.needs_confirm
    assert r.candidates[0] == "I need some water"


def test_no_speech_with_no_bank_is_none(mocks):
    mocks(NO_SPEECH, NO_BANK, corr("", no_speech=True))
    r = router.route(AUDIO, "en")
    assert r.tier == "none" and r.sentence == "" and r.candidates == [] and r.correction.no_speech and r.needs_confirm


def test_no_speech_but_clear_bank_match_rescues_the_take(mocks):
    mocks(NO_SPEECH, BANK_CLEAR, corr("", no_speech=True))
    r = router.route(AUDIO, "en")
    assert r.tier == "phrasebank+correct" and r.sentence == "I need some water, please."
    assert r.needs_confirm and not r.correction.no_speech and r.candidates[0] == r.sentence


def test_pure_silence_skips_the_bank(mocks):
    calls = mocks(SILENCE, BANK_CLEAR, corr("", no_speech=True))
    r = router.route(AUDIO, "en")
    assert r.tier == "none" and calls["match"] == []


def test_unreliable_text_without_bank_is_corrector_tier(mocks):
    asr = asr_of([("I need water", -0.4), ("I need waiter", -0.6)], reliable=False)
    mocks(asr, NO_BANK, corr("I need water", 0.5, confirm=True))
    r = router.route(AUDIO, "en")
    assert r.tier == "correct" and r.needs_confirm  # not confident (unreliable) -> never "asr"


def test_hindi_tier_asr(mocks):
    asr = asr_of([("मुझे पानी चाहिए", -0.1), ("मुझे पानी चाहिए।", -0.12)], lang="hi")
    mocks(asr, NO_BANK, corr("मुझे पानी चाहिए", 0.95, backend="skip"))
    assert router.route(AUDIO, "hi").tier == "asr"


def test_accept_match_thresholds():
    assert router.accept_match(*BANK_CLEAR)
    assert not router.accept_match([], 10)
    assert not router.accept_match(*BANK_WEAK)  # top z below MATCH_MIN_Z
    assert not router.accept_match(*BANK_TIED)  # margin below MATCH_MIN_MARGIN
    assert not router.accept_match(*BANK_TINY)  # bank too small for a z-score to mean anything
    assert router.accept_match([hit("a", "x", router.MATCH_MIN_Z)], router.MIN_BANK_PHRASES)  # single hit: margin = score


def test_phrase_match_without_bank_is_empty_and_cheap(tmp_path, monkeypatch):
    """Real stages.phrase_match: no meta.json on disk -> ([], 0) without loading anything."""
    from ankahi.match import bank as bank_mod

    monkeypatch.setattr(bank_mod, "ROOT", tmp_path / "nothing")
    assert stages.phrase_match(AUDIO, "u1", None) == ([], 0)


# ---- API: tier + match fields, timings log ---------------------------------------------------


def wav_bytes() -> bytes:
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2 * np.pi * 220 * np.arange(16000, dtype=np.float32) / 16000), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("ANKAHI_MODE", "local")
    monkeypatch.delenv("ANKAHI_API_TOKEN", raising=False)
    monkeypatch.setattr(main, "TIMINGS_LOG", tmp_path / "api_timings.jsonl")
    monkeypatch.setattr(stages, "tts_available", lambda: True)
    monkeypatch.setattr(main.voices, "voice_for", lambda uid: None)
    return TestClient(main.app)


def post(client, video=None):
    files = {"audio": ("a.wav", wav_bytes(), "audio/wav")}
    if video is not None:
        files["video"] = ("take.webm", video, "video/webm")
    return client.post("/api/v1/utterance", data={"lang": "en", "user_id": "u1"}, files=files)


def test_api_reports_tier_and_logs_it(client, mocks, tmp_path):
    mocks(CONFIDENT, NO_BANK, corr("I need some water", 0.95, backend="skip"))
    body = post(client).json()
    assert body["tier"] == "asr" and body["match"] == []
    assert body["correction"]["sentence"] == "I need some water" and body["candidates"]
    stages_seen = [t["stage"] for t in body["timings"]]
    assert stages_seen[0] == "decode" and "asr" in stages_seen and "correct" in stages_seen and stages_seen[-1] == "total"
    rec = json.loads((tmp_path / "api_timings.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["tier"] == "asr" and rec["timings"]["asr"] >= 0


def test_api_phrasebank_tier_returns_match_hits_and_timing(client, mocks, tmp_path):
    mocks(UNSURE, BANK_CLEAR, corr("I need sum water", 0.5, confirm=True))
    body = post(client).json()
    assert body["tier"] == "phrasebank+correct"
    assert body["match"][0]["text"] == "I need some water, please." and body["match"][0]["score"] == 3.1
    assert body["candidates"][0] == "I need some water, please."
    assert "match" in [t["stage"] for t in body["timings"]]
    assert body["speech"] is None and body["speech_status"] == "needs_confirm"
    rec = json.loads((tmp_path / "api_timings.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["tier"] == "phrasebank+correct" and rec["match_top"] == 3.1


def test_api_video_is_spooled_passed_to_match_and_deleted(client, mocks, monkeypatch):
    from pathlib import Path

    seen = {}
    mocks(UNSURE, NO_BANK, corr("I need sum water", 0.5, confirm=True))
    inner = stages.phrase_match  # the mock installed above

    def spy(audio, user_id=None, video_path=None, k=3, asr_logprob=None, no_speech_prob=None):
        seen["path"] = video_path
        seen["bytes"] = Path(video_path).read_bytes() if video_path else None
        return inner(audio, user_id, video_path, k, asr_logprob, no_speech_prob)

    monkeypatch.setattr(stages, "phrase_match", spy)
    assert post(client, video=b"fake-webm-bytes").json()["tier"] == "correct"
    assert seen["bytes"] == b"fake-webm-bytes" and seen["path"].endswith(".webm")
    assert not Path(seen["path"]).exists()  # temp clip removed after the request


def test_api_without_video_passes_none(client, mocks):
    calls = mocks(UNSURE, NO_BANK, corr("I need sum water", 0.5, confirm=True))
    post(client)
    assert calls["match"][0][1] is None


def test_api_no_speech_is_tier_none(client, mocks):
    mocks(NO_SPEECH, NO_BANK, corr("", no_speech=True))
    body = post(client).json()
    assert body["tier"] == "none" and body["correction"]["no_speech"] and body["candidates"] == []


def test_api_fallback_mode_reports_tier(client, monkeypatch):
    monkeypatch.setattr(stages, "fallback_stt", lambda y, lang: (UNSURE, True))
    monkeypatch.setattr(stages, "correct", lambda a, h, v, backend="ollama": corr("I need some water", 0.6, confirm=True, backend="sarvam"))
    monkeypatch.setattr(stages, "fallback_mocked", lambda: {"stt": True, "correct": True, "tts": True})
    r = client.post("/api/v1/utterance?mode=fallback", data={"lang": "en", "user_id": "u1"},
                    files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200 and r.json()["tier"] == "correct" and r.json()["match"] == []
