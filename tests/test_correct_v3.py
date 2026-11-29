"""Prompt v3 (confidence-aware correction, arXiv:2509.25048): marking, protected-word validation, wiring.

Offline: a fake backend replaces the LLM. v2 stays selectable and unchanged.
"""

from __future__ import annotations

import pytest

import ankahi.correct as corr
from ankahi.correct import correct
from ankahi.correct.prompt import PICK_VERSIONS, SCHEMA_V2, build_messages, mark_low_conf, schema_for
from ankahi.correct.scoring import protected_ok
from ankahi.types import ASRResult, Hypothesis, Timing


def hyp(text: str, conf: list[float] | None, score: float = -0.5, rank: int = 0) -> Hypothesis:
    wc = None if conf is None else list(zip(text.split(), conf))
    return Hypothesis(text=text, score=score, rank=rank, word_conf=wc)


def asr_of(lang: str, *hyps: Hypothesis) -> ASRResult:
    return ASRResult(lang=lang, hypotheses=list(hyps), model_id="canned", timing=Timing(stage="asr", ms=0.0))


EN = asr_of(
    "en",
    hyp("I have been in my chest.", [0.99, 0.98, 0.31, 0.97, 0.99, 0.9], -0.6),
    hyp("I have pain in my chest.", [0.99, 0.98, 0.55, 0.97, 0.99, 0.9], -0.9, 1),
)
HI = asr_of("hi", hyp("मुझे पानी चाहते है", [0.95, 0.96, 0.22, 0.9], -0.7), hyp("मुझे पानी चाहिए है", None, -0.8, 1))


class FakeBackend:
    name = "ollama"

    def __init__(self, reply):
        self.reply, self.calls, self.schema = reply, [], None

    def chat(self, messages):
        self.calls.append(messages)
        return self.reply


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr(corr, "CLOUD_RETRY", False)
    monkeypatch.setattr(corr, "SKIP_AGREEMENT", 2.0)  # exercise the LLM path


@pytest.fixture
def fake(monkeypatch):
    def _install(reply):
        fb = FakeBackend(reply)
        monkeypatch.setattr(corr, "get_backend", lambda backend, top1: fb)
        return fb

    return _install


# ---- prompt ------------------------------------------------------------------------------


def test_v3_registered_and_shares_v2_schema():
    assert "v3" in PICK_VERSIONS and schema_for("v3") is SCHEMA_V2 and schema_for("v2") is SCHEMA_V2


def test_v3_marks_low_confidence_words_only():
    user = build_messages(EN, [], [], "v3")[1]["content"]
    assert "0. [" in user and "I have [[been]] in my chest." in user
    assert "[[I]]" not in user and "[[chest.]]" not in user
    assert "I have pain in my chest." in user  # p=0.55 >= 0.5: not marked


def test_v3_marks_devanagari_and_system_prompt_explains_brackets():
    msgs = build_messages(HI, [], [], "v3")
    assert "मुझे पानी [[चाहते]] है" in msgs[1]["content"]
    assert "मुझे पानी चाहिए है" in msgs[1]["content"]  # no word_conf: plain
    assert "[[word]]" in msgs[0]["content"] and "NOT in brackets" in msgs[0]["content"]


def test_v2_prompt_has_no_marks_even_with_word_conf():
    assert "[[" not in build_messages(EN, [], [], "v2")[1]["content"]


def test_mark_low_conf_falls_back_to_plain_when_misaligned_or_missing():
    assert mark_low_conf(hyp("a b c", None)) == "a b c"
    h = Hypothesis(text="a b c", score=-1, rank=0, word_conf=[("a", 0.1), ("b", 0.1)])  # wrong length
    assert mark_low_conf(h) == "a b c"
    assert mark_low_conf(hyp("a b c", [0.1, 0.9, 0.2])) == "[[a]] b [[c]]"


# ---- protected_ok ------------------------------------------------------------------------


def test_protected_ok_allows_low_conf_change_rejects_high_conf_change():
    h = EN.hypotheses[0]
    assert protected_ok("I have pain in my chest.", h, "en")  # 'been' (p .31) -> 'pain'
    assert not protected_ok("You have been in my chest.", h, "en")  # 'I' (p .99) replaced
    assert not protected_ok("I have been in my back.", h, "en")  # 'chest.' (p .9) replaced
    assert not protected_ok("I have been in chest.", h, "en")  # 'my' (p .99) deleted
    assert protected_ok("I have been in my chest.", h, "en")  # unchanged
    assert protected_ok("I have been in my chest now.", h, "en")  # insertion only (bounded elsewhere)


def test_protected_ok_ignores_case_and_punctuation():
    assert protected_ok("i have pain in my chest", EN.hypotheses[0], "en")


def test_protected_ok_without_word_conf_protects_nothing():
    assert protected_ok("totally different words", HI.hypotheses[1], "hi")


def test_protected_ok_devanagari():
    h = HI.hypotheses[0]
    assert protected_ok("मुझे पानी चाहिए है", h, "hi")
    assert not protected_ok("मुझे दूध चाहते है", h, "hi")  # 'पानी' (p .96) replaced


def test_protected_threshold_is_parameter():
    h = EN.hypotheses[1]  # 'pain' p=.55
    assert protected_ok("I have pen in my chest.", h, "en", thr=0.5) is False
    assert protected_ok("I have pen in my chest.", h, "en", thr=0.6) is True


# ---- correct() wiring --------------------------------------------------------------------


def test_v3_accepts_edit_that_changes_only_low_conf_words(fake):
    fb = fake({"choice": 0, "edit": "I have pain in my chest.", "confidence": 0.8})
    c = correct(EN, [], [], skip=False, prompt_version="v3")
    assert c.sentence in ("I have pain in my chest.",)  # edit applied (equals hypothesis 1)
    assert "[[been]]" in fb.calls[0][1]["content"]


def test_v3_rejects_edit_that_changes_high_conf_word_and_keeps_chosen(fake):
    fake({"choice": 0, "edit": "I have been in my back.", "confidence": 0.9})  # 'chest.' is high confidence
    c = correct(EN, [], [], skip=False, prompt_version="v3")
    assert c.sentence == "I have been in my chest."
    assert c.mode == "select" and c.source_rank == 0


def test_v2_same_reply_is_accepted(fake):
    """Control: v2 has no protection, so the same (within-20%) edit goes through."""
    fake({"choice": 0, "edit": "I have been in my back.", "confidence": 0.9})
    c = correct(EN, [], [], skip=False, prompt_version="v2")
    assert c.sentence == "I have been in my back."


def test_v3_choice_of_other_hypothesis_is_allowed(fake):
    fake({"choice": 1, "edit": None, "confidence": 0.7})
    c = correct(EN, [], [], skip=False, prompt_version="v3")
    assert c.sentence == "I have pain in my chest." and c.source_rank == 1


def test_v3_without_word_conf_behaves_like_v2(fake):
    plain = asr_of("en", hyp("I need sum water", None, -0.5), hyp("I need some water", None, -0.7, 1))
    fake({"choice": 0, "edit": "I need some water", "confidence": 0.8})
    assert correct(plain, [], [], skip=False, prompt_version="v3").sentence == "I need some water"


def test_vocab_snap_still_applies_after_v3_rejection(fake):
    a = asr_of("en", hyp("Please call Mira now.", [0.99, 0.99, 0.9, 0.99], -0.4))
    fake({"choice": 0, "edit": None, "confidence": 0.8})
    assert correct(a, [], ["Meera"], skip=False, prompt_version="v3").sentence == "Please call Meera now."


# ---- v2h (Hinglish-aware Hindi prompt) and per-language backend / prompt selection


def test_v2h_prompt_is_hinglish_aware_and_pick_shaped():
    assert "v2h" in PICK_VERSIONS and schema_for("v2h") is SCHEMA_V2
    system, user = (m["content"] for m in build_messages(HI, [], ["शिवा"], "v2h"))
    for needle in ("Hinglish", "वॉशरूम", "Never translate", "Devanagari", "choice"):
        assert needle in system
    assert "{{" not in system and "{{" not in user and "Hinglish speaker" in user and "शिवा" in user


def test_v2h_runs_through_correct_with_fake_backend(monkeypatch):
    fb = FakeBackend({"choice": 1, "edit": None, "confidence": 0.8})
    monkeypatch.setattr(corr, "get_backend", lambda b, top1: fb)
    c = correct(HI, backend="ollama", prompt_version="v2h", skip=False)
    assert c.sentence == "मुझे पानी चाहिए है" and c.mode == "select" and c.source_rank == 1
    assert "Hinglish" in fb.calls[0][0]["content"]


def test_per_language_backend_and_prompt_selection(monkeypatch):
    seen = []
    fb = FakeBackend({"choice": 0, "edit": None, "confidence": 0.8})
    monkeypatch.setattr(corr, "get_backend", lambda b, top1: (seen.append(b), fb)[1])
    for k in ("CORRECTOR_BACKEND", "CORRECTOR_BACKEND_HI", "CORRECTOR_BACKEND_EN", "CORRECTOR_PROMPT_HI", "CORRECTOR_PROMPT"):
        monkeypatch.delenv(k, raising=False)
    correct(HI, skip=False)
    correct(EN, skip=False)
    assert seen == ["ollama", "ollama"]  # default: local Gemma for both
    assert "Hinglish" not in fb.calls[0][0]["content"]  # default prompt is v2
    monkeypatch.setenv("CORRECTOR_BACKEND_HI", "sarvam")
    monkeypatch.setenv("CORRECTOR_PROMPT_HI", "v2h")
    seen.clear()
    correct(HI, skip=False)
    correct(EN, skip=False)
    assert seen == ["sarvam", "ollama"]  # per-language: only Hindi moved
    assert "Hinglish" in fb.calls[-2][0]["content"] and "Hinglish" not in fb.calls[-1][0]["content"]
    assert correct(HI, backend="ollama", skip=False) and seen[-1] == "ollama"  # explicit argument wins
