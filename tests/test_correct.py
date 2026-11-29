"""Correction-layer tests. Offline tests use a fake backend; live tests need Ollama (skipped otherwise)."""

from __future__ import annotations

import json

import httpx
import pytest

import ankahi.correct as corr
from ankahi import config
from ankahi.asr.metrics import normalize
from ankahi.correct import CONFIRM_THRESHOLD, backends, correct, correct_batch, top_candidates
from ankahi.correct.prompt import SCHEMA, SCHEMA_V2, build_messages, hypothesis_weights
from ankahi.correct.scoring import ValidationError, edit_ok, script_ok, validate_pick, validate_reply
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



@pytest.fixture(autouse=True)
def _no_cloud_retry(monkeypatch):
    """Tests must never reach a real cloud API; the retry test opts back in explicitly."""
    monkeypatch.setattr(corr, "CLOUD_RETRY", False)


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


@pytest.fixture(autouse=True)
def _no_skip_by_default(monkeypatch):
    """Existing tests exercise the LLM path on strongly agreeing canned lists; skip tests opt back in."""
    monkeypatch.setattr(corr, "SKIP_AGREEMENT", 2.0)


@pytest.fixture
def skip_on(monkeypatch):
    monkeypatch.setattr(corr, "SKIP_AGREEMENT", 0.85)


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
    assert seen["body"]["response_format"]["json_schema"]["schema"] == SCHEMA_V2  # v2 is the default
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
    # Like the real collapsed stubs: a loop collapsed to a word, penalised below log(0.1). (A bare filler stub
    # would now be "Didn't catch that": see the guard tests at the end of this file.)
    asr = mk("en", [("water", -3.17), ("water please", -3.4), ("wait", -3.5)])
    fake({"sentence": "water", "confidence": 0.97, "mode": "select", "source_rank": 0})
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


# ---- v2 constrained pick --------------------------------------------------------------------

def test_v2_schema_and_prompt():
    assert SCHEMA_V2["required"] == ["choice", "edit", "confidence"]
    msgs = build_messages(SELECT["en"], [], [])  # default version is v2
    assert '"choice"' in msgs[0]["content"] and "0. [" in msgs[1]["content"] and "{{" not in msgs[1]["content"]
    assert '"sentence"' in build_messages(SELECT["en"], [], [], "v1")[0]["content"]  # v1 still selectable
    with pytest.raises(ValueError):
        build_messages(SELECT["en"], [], [], "v9")


def test_validate_pick():
    r = validate_pick({"choice": 2, "edit": "  a  b ", "confidence": 90}, 5)
    assert r.choice == 2 and r.edit == "a b" and r.confidence == 0.9
    assert validate_pick({"choice": 0, "edit": "", "confidence": 0.5}, 1).edit is None
    for bad in [{"choice": 5, "edit": None, "confidence": 0.5}, {"choice": -1, "edit": None, "confidence": 0.5},
                {"choice": "first", "edit": None, "confidence": 0.5}, {"edit": None, "confidence": 0.5}]:
        with pytest.raises(ValueError):
            validate_pick(bad, 5)


def test_edit_ok_guard():
    hyp = "please call Mira now to help me"  # 7 words -> limit max(1, 1) = 1
    assert edit_ok("please call Meera now to help me", hyp, "en")  # 1-word fix
    assert not edit_ok("please call Meera right now to help me", hyp, "en")  # 2 edits
    assert not edit_ok("I would like some tea and biscuits thanks", hyp, "en")  # rewrite
    assert not edit_ok("कृपया मीरा को बुलाओ", hyp, "en")  # wrong script / translation
    assert edit_ok("hi there", "hi there", "en") and not edit_ok("", hyp, "en")
    assert edit_ok("मुझे पानी दो", "मुझे पानी चाहिए", "hi")  # 1 of 3 words
    assert not edit_ok("मुझे चाय दो", "मुझे पानी चाहिए", "hi")  # 2 of 3 words


def test_v2_pick_selects_lower_ranked(fake):
    fake({"choice": 2, "edit": None, "confidence": 0.9})
    c = correct(SELECT["en"])
    assert c.mode == "select" and c.source_rank == 2 and c.sentence == "I want the glass of water."


def test_v2_small_edit_accepted(fake):
    asr, hist, vocab, word = VOCAB_EDIT["en"]
    fake({"choice": 0, "edit": "Please call Meera now.", "confidence": 0.9})
    c = correct(asr, hist, vocab)
    assert c.mode == "edit" and c.source_rank is None and "Meera" in c.sentence


def test_v2_big_rewrite_discarded(fake):
    fb = fake({"choice": 1, "edit": "Please ring the doctor right away for me", "confidence": 0.9})
    c = correct(VOCAB_EDIT["en"][0])
    assert c.mode == "select" and c.source_rank == 1 and c.sentence == "Please call Meer now."
    assert len(fb.calls) == 1


def test_v2_wrong_script_edit_discarded(fake):
    fake({"choice": 0, "edit": "I want water", "confidence": 0.9})
    c = correct(SELECT["hi"])
    assert c.mode == "select" and c.sentence == SELECT["hi"].hypotheses[0].text


@pytest.mark.parametrize("bad", [
    {"choice": 9, "edit": None, "confidence": 0.9},
    {"choice": "x", "edit": None, "confidence": 0.9},
    {"choice": None, "edit": None, "confidence": 0.9},
])
def test_v2_invalid_choice_falls_back(fake, bad):
    fake(bad)
    c = correct(SELECT["ta"])
    assert c.mode == "fallback_top1" and c.needs_confirm and c.sentence == SELECT["ta"].hypotheses[0].text


def test_v2_low_asr_still_forces_confirm(fake):
    fake({"choice": 0, "edit": None, "confidence": 0.99})
    assert correct(GARBAGE["en"]).needs_confirm


def test_v1_prompt_version_still_works(fake):
    fb = fake({"sentence": "I want a glass of water.", "confidence": 0.95, "mode": "select", "source_rank": 0})
    c = correct(SELECT["en"], prompt_version="v1")
    assert c.mode == "select" and not c.needs_confirm
    assert '"sentence"' in fb.calls[0][0]["content"]


def test_vocab_snapping_still_applies_on_pick(fake):
    asr, hist, vocab, word = VOCAB_EDIT["en"]
    fake({"choice": 0, "edit": None, "confidence": 0.9})
    c = correct(asr, hist, vocab)
    assert word in c.sentence.lower() and c.mode == "edit"


# ---- openai ---------------------------------------------------------------------------------

def test_openai_no_key_mock(monkeypatch, caplog):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    with caplog.at_level("WARNING", logger="ankahi.correct"):
        c = correct(SELECT["en"], backend="openai")
    assert c.sentence == SELECT["en"].hypotheses[0].text
    assert c.backend == "none" and c.confidence <= 0.3 and c.needs_confirm
    assert "OPENAI_API_KEY" in caplog.text


def _openai_client(monkeypatch, handler):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config, "OPENAI_MODEL", "test-mini")
    monkeypatch.setattr(backends, "_client", httpx.Client(transport=httpx.MockTransport(handler)))


def _ok(content: dict) -> httpx.Response:
    msg = {"role": "assistant", "content": json.dumps(content)}
    return httpx.Response(200, json={"choices": [{"index": 0, "message": msg}]})


def test_openai_request_shape(monkeypatch):
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), req.headers.get("authorization"), json.loads(req.content), req.extensions["timeout"]))
        return _ok({"choice": 0, "edit": None, "confidence": 0.9})

    _openai_client(monkeypatch, handler)
    c = correct(SELECT["en"], backend="openai")
    assert c.backend == "openai" and c.mode == "select" and not c.needs_confirm
    url, auth, body, timeout = seen[0]
    assert len(seen) == 1 and url == backends.OPENAI_URL and auth == "Bearer sk-test"
    assert body["model"] == "test-mini" and body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA_V2
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert timeout["read"] == 15.0
    backends._client = None


def test_openai_drops_rejected_temperature(monkeypatch):
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0"}})
        return _ok({"choice": 0, "edit": None, "confidence": 0.9})

    _openai_client(monkeypatch, handler)
    c = correct(SELECT["en"], backend="openai")
    assert c.backend == "openai" and len(bodies) == 2 and "temperature" not in bodies[1]
    backends._client = None


def test_openai_http_error_falls_back(monkeypatch):
    _openai_client(monkeypatch, lambda req: httpx.Response(401, json={"error": "bad key"}))
    c = correct(SELECT["en"], backend="openai")
    assert c.mode == "fallback_top1" and c.needs_confirm
    backends._client = None


def test_openai_model_resolution_order(monkeypatch):
    pick = backends.pick_openai_model
    assert pick({"gpt-4o", "gpt-6-luna", "gpt-5.6-luna", "gpt-5-nano"}) == "gpt-5.6-luna"
    assert pick({"gpt-4o", "gpt-6-luna", "gpt-5-nano"}) == "gpt-6-luna"
    assert pick({"gpt-4o", "gpt-7-luna", "gpt-7-luna-2026-01-01", "gpt-5-nano"}) == "gpt-7-luna"
    assert pick({"gpt-4o", "gpt-4o-mini", "gpt-5-nano"}) == "gpt-5-nano"
    assert pick({"gpt-4o"}) == backends.OPENAI_DEFAULT_MODEL
    # via the /v1/models call, only when OPENAI_MODEL is empty
    monkeypatch.setattr(config, "OPENAI_MODEL", "")
    monkeypatch.setattr(backends, "_openai_model_cache", {})
    listing = {"data": [{"id": "gpt-4o"}, {"id": "gpt-6-luna"}]}
    monkeypatch.setattr(backends, "_client", httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=listing))))
    assert backends.resolve_openai_model("k") == "gpt-6-luna"
    monkeypatch.setattr(config, "OPENAI_MODEL", "pinned")
    assert backends.resolve_openai_model("k") == "pinned"
    backends._client = None


def test_sarvam_uses_v2_schema_and_reply(monkeypatch):
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return _ok({"choice": 1, "edit": None, "confidence": 0.9})

    monkeypatch.setattr(config, "SARVAM_API_KEY", "sk_test")
    monkeypatch.setattr(backends, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    c = correct(SELECT["hi"], backend="sarvam")
    assert c.backend == "sarvam" and c.source_rank == 1
    assert seen["body"]["response_format"]["json_schema"]["schema"] == SCHEMA_V2
    backends._client = None


# ---- top_candidates -------------------------------------------------------------------------

def _corr(sentence: str) -> Correction:
    return Correction(sentence=sentence, confidence=0.5, mode="select", source_rank=0, needs_confirm=True,
                      backend="ollama", timing=Timing(stage="correct", ms=0.0))


def test_top_candidates_order_and_dedup():
    asr = SELECT["en"]  # hyps 0 and 1 differ only by the final period
    out = top_candidates(asr, _corr("I want the glass of water."))
    assert out == ["I want the glass of water.", "I want a glass of water.", "Eye want a glass of water."]
    assert top_candidates(asr, _corr("I want the glass of water."), k=1) == ["I want the glass of water."]
    assert len(top_candidates(asr, _corr("I want the glass of water."), k=10)) == 4  # 5 hyps, 1 duplicate pair


def test_top_candidates_sorted_by_score_and_edit_first():
    asr = mk("en", [("low one", -1.0), ("best one", -0.1), ("mid one", -0.5)])
    assert top_candidates(asr, _corr("Edited One")) == ["Edited One", "best one", "mid one"]
    assert top_candidates(asr, _corr("BEST one!")) == ["BEST one!", "mid one", "low one"]


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_top_candidates_indic(lang):
    asr = SELECT[lang]
    out = top_candidates(asr, _corr(asr.hypotheses[0].text))
    assert len(out) == 3 and out[0] == asr.hypotheses[0].text
    assert len({normalize(t, lang) for t in out}) == 3


# ---- skip-the-LLM + agreement-based confirm rule (29 Nov) --------------------------------------

AGREE = {  # strongly agreeing, clean decodes
    "en": mk("en", [("I need some water please.", -0.14), ("I need some water, please.", -0.20), ("I need some water please", -0.30)]),
    "hi": mk("hi", [("मुझे पानी चाहिए", -0.20), ("मुझे पानी चाहिए।", -0.25), ("मुझे पानी चाहिए", -0.30)]),
    "ta": mk("ta", [("எனக்கு தண்ணீர் வேண்டும்", -0.20), ("எனக்கு தண்ணீர் வேண்டும்.", -0.30)]),
}


class Boom:
    name = "boom"
    schema = None

    def chat(self, messages):
        raise AssertionError("LLM must not be called")


@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_skip_when_nbest_agree(skip_on, monkeypatch, lang):
    monkeypatch.setattr(corr, "get_backend", lambda b, t: Boom())
    asr = AGREE[lang]
    assert corr.should_skip(asr)
    c = correct(asr)
    assert c.backend == "skip" and c.mode == "select" and c.source_rank == 0
    assert c.sentence == asr.hypotheses[0].text and not c.needs_confirm


def test_skip_still_snaps_vocab(skip_on, monkeypatch):
    monkeypatch.setattr(corr, "get_backend", lambda b, t: Boom())
    asr = mk("en", [("Please call Mira now.", -0.2), ("Please call Mira now", -0.25), ("Please call Mira now.", -0.3)])
    c = correct(asr, [], ["Meera"])
    assert c.backend == "skip" and "Meera" in c.sentence and c.mode == "edit" and c.source_rank is None


def test_no_skip_when_disagree_low_score_or_loop(skip_on):
    assert not corr.should_skip(GARBAGE["en"])
    assert not corr.should_skip(mk("en", [("I need some water", -0.9), ("I need some water", -1.0)]))  # score floor
    assert not corr.should_skip(mk("en", [("water", -3.17), ("water", -3.2)]))  # penalised loop stub
    assert not corr.should_skip(mk("en", [("I want water", -0.1), ("send the nurse", -0.12), ("call my son now", -0.15)]))


def test_skip_disabled_by_flag(skip_on, fake):
    fb = fake({"sentence": AGREE["en"].hypotheses[0].text, "confidence": 0.9, "mode": "select", "source_rank": 0})
    c = correct(AGREE["en"], skip=False)
    assert c.backend == "ollama" and len(fb.calls) == 1


def test_llm_edit_off_top1_forces_confirm(fake):
    asr = mk("en", [("I need some water", -0.3), ("I need some waiter", -0.35), ("I need some water", -0.4)])
    fake({"choice": 1, "edit": None, "confidence": 0.99})
    c = correct(asr, [], [])
    assert c.sentence == "I need some waiter" and c.needs_confirm


def test_llm_confidence_alone_does_not_decide_confirm(fake):
    asr = mk("en", [("I need some water", -0.3), ("I need some water.", -0.35), ("I need some water", -0.4)])
    fake({"choice": 0, "edit": None, "confidence": 0.05})  # LLM unsure, n-best agree
    assert not correct(asr, [], []).needs_confirm


def test_low_agreement_confirms(fake):
    asr = mk("en", [("I want water", -0.3), ("send the nurse now", -0.35), ("call my son", -0.4)])
    fake({"choice": 0, "edit": None, "confidence": 0.99})
    assert correct(asr, [], []).needs_confirm


# --- local Gemma down -> one cloud retry (text only) ---

def test_ollama_failure_retries_openai(monkeypatch):
    from ankahi import config
    from ankahi.correct.backends import BackendError

    class Down:
        name = "ollama"
        schema = None
        def chat(self, messages):
            raise BackendError("connection refused")

    class Cloud:
        name = "openai"
        schema = None
        def chat(self, messages):
            return {"choice": 0, "edit": None, "confidence": 0.9}

    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(corr, "CLOUD_RETRY", True)
    monkeypatch.setattr(corr, "get_backend", lambda backend, top1: Down() if backend == "ollama" else Cloud())
    asr = mk("en", [("I need some water", -0.3), ("I need sum water", -0.9)])
    c = correct(asr, [], [], skip=False)
    assert c.backend == "openai" and c.sentence == "I need some water"


def test_ollama_failure_without_cloud_falls_back_to_top1(monkeypatch):
    from ankahi.correct.backends import BackendError

    class Down:
        name = "ollama"
        schema = None
        def chat(self, messages):
            raise BackendError("connection refused")

    monkeypatch.setattr(corr, "CLOUD_RETRY", False)
    monkeypatch.setattr(corr, "get_backend", lambda backend, top1: Down())
    c = correct(mk("en", [("I need some water", -0.3)]), [], [], skip=False)
    assert c.mode == "fallback_top1" and c.needs_confirm


# ---- hallucination guard: "Didn't catch that" ---------------------------------------------------


def _flagged(lang="en", reason="vad", **kw) -> ASRResult:
    return ASRResult(
        lang=lang, hypotheses=[Hypothesis(text="", score=-10.0, rank=0)], model_id="canned", timing=Timing(stage="asr", ms=0.0),
        no_speech=True, reliable=False, reject_reason=reason, **kw,
    )


@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
def test_no_speech_result_is_didnt_catch(skip_on, monkeypatch, lang):
    monkeypatch.setattr(corr, "get_backend", lambda b, t: Boom())  # the LLM must never be consulted
    c = correct(_flagged(lang))
    assert c.no_speech and c.sentence == "" and c.needs_confirm and c.confidence == 0.0 and c.backend == "none"
    assert top_candidates(_flagged(lang), c) == []


@pytest.mark.parametrize("lang,filler", [("en", "uh-huh uh-huh"), ("en", "Hmm."), ("en", "Thanks for watching!"), ("hi", "हम्म"), ("ta", "ம்ம்")])
def test_filler_top1_never_passes_even_when_nbest_agree(skip_on, monkeypatch, lang, filler):
    """The exact bug: all beams agree on a filler with a good score; the skip rule used to pass it as confident."""
    monkeypatch.setattr(corr, "get_backend", lambda b, t: Boom())
    asr = mk(lang, [(filler, -0.1), (filler, -0.12), (filler, -0.15)])  # a legacy/foreign ASRResult without guard flags
    assert not corr.should_skip(asr)
    c = correct(asr)
    assert c.no_speech and c.sentence == "" and c.needs_confirm


def test_unreliable_top1_never_skips_and_forces_confirm(skip_on, fake):
    asr = AGREE["en"].model_copy(update={"reliable": False, "reject_reason": "low_logprob"})
    assert not corr.should_skip(asr)
    fb = fake({"choice": 0, "edit": None, "confidence": 0.99})
    c = correct(asr)
    assert len(fb.calls) == 1 and c.needs_confirm and not c.no_speech


def test_llm_filler_reply_becomes_didnt_catch(fake):
    fake({"choice": 0, "edit": None, "confidence": 0.9})
    c = correct(mk("en", [("uh-huh uh-huh", -0.2), ("I want water", -0.3)]), skip=False)  # LLM picks the filler
    assert c.no_speech and c.sentence == ""


def test_real_sentence_unaffected_by_guard(skip_on, monkeypatch):
    monkeypatch.setattr(corr, "get_backend", lambda b, t: Boom())
    c = correct(AGREE["en"])
    assert not c.no_speech and c.sentence and c.backend == "skip"
