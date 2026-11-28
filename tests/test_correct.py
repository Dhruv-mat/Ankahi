"""Correction-layer tests. Offline tests use a fake backend; live tests need Ollama (skipped otherwise)."""

from __future__ import annotations

import json

import httpx
import pytest

import ankahi.correct as corr
from ankahi import config
from ankahi.asr.metrics import normalize
from ankahi.correct import CONFIRM_THRESHOLD, backends, correct, correct_batch
from ankahi.correct.prompt import SCHEMA, build_messages, hypothesis_weights
from ankahi.correct.scoring import ValidationError, script_ok, validate_reply
from ankahi.types import ASRResult, Correction, Hypothesis, Timing


def mk(lang: str, items: list[tuple[str, float]]) -> ASRResult:
    return ASRResult(
        lang=lang,
        hypotheses=[Hypothesis(text=t, score=s, rank=i) for i, (t, s) in enumerate(items)],
        model_id="canned",
        timing=Timing(stage="asr", ms=0.0),
    )


# ---- canned n-best lists -------------------------------------------------------------------

SELECT = {
    "en": mk("en", [
        ("I want a glass of water.", -0.15), ("I want a glass of water", -0.18),
        ("I want the glass of water.", -0.40), ("Eye want a glass of water.", -0.60),
        ("I want a class of water.", -0.70),
    ]),
    "hi": mk("hi", [
        ("मुझे पानी चाहिए", -0.20), ("मुझे पानी चाहिये", -0.30), ("मुझे पानी चाहिए।", -0.35),
        ("मुझे पानी चाहते", -0.80), ("मुझसे पानी चाहिए", -0.90),
    ]),
    "ta": mk("ta", [
        ("எனக்கு தண்ணீர் வேண்டும்", -0.20), ("எனக்கு தண்ணீர் வேண்டு", -0.50),
        ("எனக்கு தன்னீர் வேண்டும்", -0.60), ("எனக்கு தண்ணி வேண்டும்", -0.70),
        ("என்க்கு தண்ணீர் வேண்டும்", -0.90),
    ]),
}

# (n-best, history, vocab, vocab word expected in the output)
VOCAB_EDIT = {
    "en": (mk("en", [
        ("Please call Mira now.", -0.50), ("Please call Meer now.", -0.60), ("Please call mirror now.", -0.70),
        ("Please call Mera now.", -0.80), ("Please fall Mira now.", -0.90),
    ]), ["Who should I call?"], ["Meera", "physiotherapist"], "meera"),
    "hi": (mk("hi", [
        ("मुझे डॉक्टर सर्मा से मिलना है", -0.50), ("मुझे डॉक्टर शर्म से मिलना है", -0.60),
        ("मुझे डॉक्टर सरमा से मिलना है", -0.70), ("मुझे डॉक्टर से मिलना है", -0.90),
        ("मुझे डॉक्टर सर्मा से मिलता है", -1.00),
    ]), [], ["डॉक्टर शर्मा"], "शर्मा"),
    "ta": (mk("ta", [
        ("நான் கவிதா வீட்டுக்கு போகணும்", -0.50), ("நான் கவித வீட்டுக்கு போகணும்", -0.60),
        ("நான் கபிதா வீட்டுக்கு போகணும்", -0.70), ("நான் கவிதா வீட்டு போகணும்", -0.80),
        ("நான் கவித்தா வீட்டுக்கு போகணும்", -0.90),
    ]), [], ["கவிதா"], "கவிதா"),
}
# The Tamil row above has "கவிதா" already in top-1; make it an actual edit by swapping the top two.
_ta = VOCAB_EDIT["ta"][0].hypotheses
_ta[0].text, _ta[1].text = _ta[1].text, _ta[0].text

GARBAGE = {
    "en": mk("en", [
        ("blorp the fen garn", -2.6), ("glass under quiet", -2.7), ("mm ah tor", -2.8),
        ("the pen is shaw", -2.9), ("ok fish nine", -3.0),
    ]),
    "hi": mk("hi", [
        ("कल बंद मोर", -2.6), ("हम तक पीला", -2.7), ("आ ना सो", -2.8), ("पत्थर घर नल", -2.9), ("जी मक", -3.0),
    ]),
    "ta": mk("ta", [
        ("கல் மர பூ", -2.6), ("அது நீ வா", -2.7), ("ம் ஆ ஓ", -2.8), ("பல் கண் தோ", -2.9), ("சொ மா", -3.0),
    ]),
}


class FakeBackend:
    name = "ollama"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def fake(monkeypatch):
    def _install(reply):
        fb = FakeBackend(reply)
        monkeypatch.setattr(corr, "get_backend", lambda backend, top1: fb)
        return fb

    return _install


# ---- schema / validation --------------------------------------------------------------------

def test_schema_shape():
    assert set(SCHEMA["required"]) == {"sentence", "confidence", "mode", "source_rank"}
    assert SCHEMA["properties"]["mode"]["enum"] == ["select", "edit"]
    assert SCHEMA["properties"]["source_rank"]["type"] == ["integer", "null"]


def test_validate_reply_good_and_bad():
    r = validate_reply({"sentence": "  hi   there ", "confidence": 0.9, "mode": "select", "source_rank": 1})
    assert r.sentence == "hi there" and r.source_rank == 1
    assert validate_reply({"sentence": "x", "confidence": 85, "mode": "edit", "source_rank": None}).confidence == 0.85
    assert validate_reply({"sentence": "x", "confidence": -3, "mode": "edit", "source_rank": None}).confidence == 0.0
    for bad in [
        {"sentence": "", "confidence": 0.5, "mode": "select", "source_rank": 0},
        {"sentence": "x", "confidence": 0.5, "mode": "rewrite", "source_rank": 0},
        {"sentence": "x", "confidence": "high", "mode": "select", "source_rank": 0},
        {"confidence": 0.5, "mode": "select", "source_rank": 0},
    ]:
        with pytest.raises(ValidationError):
            validate_reply(bad)


def test_parse_json_tolerates_fences_and_think():
    obj = backends.parse_json('<think>hmm</think>```json\n{"sentence": "a", "confidence": 1, "mode": "select", "source_rank": 0}\n```')
    assert obj["sentence"] == "a"
    with pytest.raises(backends.BackendError):
        backends.parse_json("no json here")


def test_invalid_reply_falls_back(fake):
    fake({"sentence": "I want water", "confidence": 0.9, "mode": "guess", "source_rank": 0})
    c = correct(SELECT["en"])
    assert c.mode == "fallback_top1" and c.needs_confirm and c.backend == "none"


def test_prompt_contents():
    asr, hist, vocab, _ = VOCAB_EDIT["hi"]
    msgs = build_messages(asr, ["a", "b", "c", "d"], vocab)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "Devanagari" in msgs[0]["content"] and "Never translate" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "डॉक्टर शर्मा" in user and "- a" not in user and "- d" in user  # last 3 turns only
    assert "0. [" in user and "{{" not in user
    w = hypothesis_weights([h.score for h in asr.hypotheses])
    assert abs(sum(w) - 1) < 1e-9 and w == sorted(w, reverse=True)


def test_client_url():
    assert backends.client_url("http://0.0.0.0:11435") == "http://127.0.0.1:11435"
    assert backends.client_url("0.0.0.0") == "http://127.0.0.1:11434"
    assert backends.client_url("localhost:11434") == "http://localhost:11434"
    assert backends.client_url("") == "http://localhost:11434"


def test_script_ok():
    assert script_ok("मुझे पानी चाहिए", "मुझे पानी चाहिए", "hi")
    assert not script_ok("I want water", "मुझे पानी चाहिए", "hi")
    assert not script_ok("mujhe paani chahiye", "मुझे पानी चाहिए", "hi")
    assert not script_ok("मुझे पानी", "எனக்கு தண்ணீர்", "ta")


# ---- offline behaviour with a fake LLM -----------------------------------------------------

@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_select_offline(fake, lang):
    asr = SELECT[lang]
    fake({"sentence": asr.hypotheses[0].text, "confidence": 0.95, "mode": "select", "source_rank": 0})
    c = correct(asr)
    assert isinstance(c, Correction)
    assert c.mode == "select" and c.source_rank == 0 and c.backend == "ollama"
    assert c.confidence >= CONFIRM_THRESHOLD and not c.needs_confirm
    assert c.timing.stage == "correct" and c.timing.ms >= 0


def test_select_reconciled_from_text(fake):
    """LLM says edit but returns a hypothesis verbatim (modulo punctuation) -> select that rank."""
    asr = SELECT["en"]
    fake({"sentence": "i want the glass of water", "confidence": 0.9, "mode": "edit", "source_rank": None})
    c = correct(asr)
    assert c.mode == "select" and c.source_rank == 2 and c.sentence == "I want the glass of water."


@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_vocab_edit_offline(fake, lang):
    asr, hist, vocab, word = VOCAB_EDIT[lang]
    target = {"en": "Please call Meera now.", "hi": "मुझे डॉक्टर शर्मा से मिलना है", "ta": "நான் கவிதா வீட்டுக்கு போகணும்"}[lang]
    fake({"sentence": target, "confidence": 0.9, "mode": "edit", "source_rank": None})
    c = correct(asr, hist, vocab)
    assert word in normalize(c.sentence, lang)
    assert c.backend == "ollama" and c.mode in ("edit", "select")
    assert c.confidence >= CONFIRM_THRESHOLD and not c.needs_confirm, c


def test_vocab_word_without_vocab_needs_confirm(fake):
    """Same edit but the word is not supported by anything -> treated as invented, must confirm."""
    asr, hist, _, _ = VOCAB_EDIT["en"]
    fake({"sentence": "Please call Rebecca now.", "confidence": 0.9, "mode": "edit", "source_rank": None})
    c = correct(asr, hist, [])
    assert c.needs_confirm


@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_garbage_low_confidence_offline(fake, lang):
    asr = GARBAGE[lang]
    # Even an over-confident LLM cannot push garbage over the threshold.
    fake({"sentence": asr.hypotheses[0].text, "confidence": 1.0, "mode": "select", "source_rank": 0})
    c = correct(asr)
    assert c.confidence < CONFIRM_THRESHOLD and c.needs_confirm


def test_translation_rejected(fake):
    fake({"sentence": "I want water", "confidence": 0.99, "mode": "edit", "source_rank": None})
    c = correct(SELECT["hi"])
    assert c.mode == "fallback_top1" and c.sentence == SELECT["hi"].hypotheses[0].text


def test_backend_exception_fallback(fake):
    fake(backends.BackendError("boom"))
    c = correct(SELECT["ta"])
    assert c.mode == "fallback_top1" and c.confidence <= 0.3 and c.needs_confirm


def test_ollama_down_fallback(monkeypatch):
    monkeypatch.setattr(backends, "OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens on port 9
    for lang in ("en", "hi", "ta"):
        asr = SELECT[lang]
        c = correct(asr, ["hello"], ["Meera"])
        assert c.mode == "fallback_top1" and c.backend == "none"
        assert c.sentence == asr.hypotheses[0].text and c.source_rank == 0
        assert c.confidence <= 0.3 and c.needs_confirm
        assert c.timing.ms < 5000


def test_unknown_backend():
    with pytest.raises(ValueError):
        correct(SELECT["en"], backend="gpt")


# ---- sarvam ---------------------------------------------------------------------------------

def test_sarvam_mock_without_key(monkeypatch, caplog):
    monkeypatch.setattr(config, "SARVAM_API_KEY", "")
    with caplog.at_level("WARNING", logger="ankahi.correct"):
        c = correct(SELECT["hi"], backend="sarvam")
    assert c.sentence == SELECT["hi"].hypotheses[0].text
    assert c.backend == "none" and c.confidence <= 0.3 and c.needs_confirm
    assert "SARVAM_API_KEY" in caplog.text


def test_sarvam_request_shape(monkeypatch):
    """Real client path against a mocked transport (the live API is untested: no key)."""
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        content = json.dumps({"sentence": "मुझे पानी चाहिए", "confidence": 0.9, "mode": "select", "source_rank": 0})
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]})

    monkeypatch.setattr(config, "SARVAM_API_KEY", "sk_test")
    monkeypatch.setattr(backends, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    c = correct(SELECT["hi"], backend="sarvam")
    assert c.backend == "sarvam" and c.mode == "select" and not c.needs_confirm
    assert seen["url"] == backends.SARVAM_URL and seen["auth"] == "Bearer sk_test"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert seen["body"]["temperature"] == 0
    backends._client = None


# ---- live Ollama ----------------------------------------------------------------------------

def _ollama_up() -> bool:
    try:
        url = backends.client_url(backends.OLLAMA_HOST)
        r = httpx.get(f"{url}/api/tags", timeout=2.0)
        names = [m["name"] for m in r.json().get("models", [])]
        return r.status_code == 200 and backends.OLLAMA_MODEL in names
    except Exception:
        return False


live = pytest.mark.skipif(not _ollama_up(), reason="Ollama or model not reachable")


@pytest.fixture(scope="module")
def warm():
    assert corr.warmup(), "Ollama warmup failed"


@live
@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_live_select(warm, lang):
    asr = SELECT[lang]
    c = correct(asr)
    assert c.backend == "ollama", c
    # Rank 0 and 2 differ only in punctuation for hi; any of the clean candidates is acceptable.
    assert normalize(c.sentence, lang) in {normalize(h.text, lang) for h in asr.hypotheses[:3]}, c
    assert c.confidence >= CONFIRM_THRESHOLD and not c.needs_confirm, c


@live
@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_live_vocab_edit(warm, lang):
    asr, hist, vocab, word = VOCAB_EDIT[lang]
    c = correct(asr, hist, vocab)
    assert c.backend == "ollama", c
    assert word in normalize(c.sentence, lang), c


@live
@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_live_garbage(warm, lang):
    c = correct(GARBAGE[lang])
    assert c.needs_confirm and c.confidence < CONFIRM_THRESHOLD, c


@live
def test_live_batch(warm):
    out = correct_batch([SELECT["en"], (VOCAB_EDIT["en"][0], VOCAB_EDIT["en"][1], VOCAB_EDIT["en"][2])])
    assert len(out) == 2 and all(o.backend == "ollama" for o in out)


# --- deterministic personal-vocabulary snapping (added after the live vocab test regressed) ---

@pytest.mark.parametrize("sentence,vocab,expected,changed", [
    ("Please call Mira now.", ["Meera"], "Please call Meera now.", True),
    ("Ask Rahool to come", ["Rahul"], "Ask Rahul to come", True),
    ("I need near the window", ["Meera"], "I need near the window", False),
    ("Call Maya please", ["Meera"], "Call Maya please", False),
    ("I am fine", ["Fatima"], "I am fine", False),
    ("Give me paracetamol", ["Paracetamol"], "Give me paracetamol", False),
    ("anything", [], "anything", False),
])
def test_apply_vocab(sentence, vocab, expected, changed):
    from ankahi.correct import apply_vocab

    assert apply_vocab(sentence, vocab) == (expected, changed)


# --- low ASR score -> always confirm (guard-collapsed loop stubs land here) ---

def test_low_asr_score_forces_confirm_even_if_llm_is_confident(fake):
    # Like the real collapsed stubs: every beam looped, collapsed to "hmm", penalised below log(0.1).
    asr = mk("en", [("hmm", -3.17), ("hmm hmm", -3.4), ("um", -3.5)])
    fake({"sentence": "hmm", "confidence": 0.97, "mode": "select", "source_rank": 0})
    c = correct(asr, [], [])
    assert c.mode == "select" and c.needs_confirm, c


def test_normal_asr_score_not_forced_to_confirm(fake):
    asr = mk("en", [("I need some water", -0.3), ("I need sum water", -0.9), ("I need some waiter", -1.1)])
    fake({"sentence": "I need some water", "confidence": 0.95, "mode": "select", "source_rank": 0})
    assert not correct(asr, [], []).needs_confirm


def test_collapsed_loop_score_is_penalised():
    from ankahi.asr import nbest

    assert nbest.LOOP_PENALTY > 0
    assert -0.2 - nbest.LOOP_PENALTY < corr.LOW_ASR_SCORE  # a confident loop still ends up below the confirm line
