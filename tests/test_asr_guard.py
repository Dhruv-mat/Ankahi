"""Repetition / length guard for the n-best decoder (ankahi/asr/nbest.py).

CPU tests: loop collapser, length cap. GPU test: inputs that used to make Whisper loop
(8 s of low-level noise, a TORGO TRAIN single-word clip) no longer yield long outputs.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ankahi.asr import nbest
from ankahi.asr.nbest import GuardConfig, collapse_loops, max_new_tokens

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ collapse_loops (CPU)


def test_collapse_unigram_loop():
    assert collapse_loops("Hey, hey, hey, hey, hey, hey.") == "Hey,"
    assert collapse_loops("so hmm hmm hmm hmm hmm hmm hmm okay") == "so hmm okay"


def test_collapse_keeps_legit_repetition():
    assert collapse_loops("no no no stop") == "no no no stop"  # exactly K=3 is allowed
    assert collapse_loops("बहुत बहुत अच्छा") == "बहुत बहुत अच्छा"
    assert collapse_loops("one two three one two three one two three") == "one two three one two three one two three"
    assert collapse_loops("the quick brown fox") == "the quick brown fox"


def test_collapse_ngram_loops():
    assert collapse_loops("I said a b a b a b a b a b end") == "I said a b end"
    assert collapse_loops("go to the shop " * 6 + "now") == "go to the shop now"
    assert collapse_loops("So, I'm going to show you how " * 8) == "So, I'm going to show you how"  # 6-word phrase


def test_collapse_indic_and_threshold():
    assert collapse_loops("बहुत बहुत बहुत बहुत बहुत बहुत अच्छा") == "बहुत अच्छा"
    assert collapse_loops("தண்ணீர் " * 10) == "தண்ணீர்"
    assert collapse_loops("a a a a b", k=4) == "a a a a b"
    assert collapse_loops("a a a a a b", k=4) == "a b"
    assert collapse_loops("a a a a b", k=0) == "a a a a b"  # off


def test_collapse_mid_sentence_and_multiple_loops():
    assert collapse_loops("x y z z z z z z z q q q q q q w") == "x y z q w"
    assert collapse_loops("") == ""


# ------------------------------------------------------------------ length cap (CPU)


def test_max_new_tokens_formula():
    cfg = GuardConfig(margin=1.5, base=16)
    for lang, rate in nbest.TOKENS_PER_SEC.items():
        want = int(np.ceil(8.0 * rate * 1.5)) + 16
        assert max_new_tokens(8.0, lang, 440, cfg) == min(440, want)
    assert max_new_tokens(0.1, "en", 440, cfg) >= 16  # tiny clip keeps the base allowance
    assert max_new_tokens(30.0, "ta", 440, cfg) <= 440  # never above the model limit
    assert max_new_tokens(30.0, "ta", 100, cfg) == 100
    assert max_new_tokens(8.0, "en", 440, replace(cfg, length_cap=False)) == 440
    assert max_new_tokens(2.0, "en", 440, cfg) < max_new_tokens(8.0, "en", 440, cfg)


def test_defaults_are_on():
    # Importing nbest without env overrides: cap and collapse ON.
    assert nbest.GUARD.length_cap and nbest.GUARD.collapse_k == 3


def test_cap_covers_normal_speech():
    """Calibration sanity: the cap never allows fewer tokens than the p99 speaking rate needs."""
    for lang in ("en", "hi", "ta"):
        # a 10 s clip at the calibrated p99 rate needs rate*10 tokens; cap must exceed it by the margin
        assert max_new_tokens(10.0, lang, 440, GuardConfig()) >= 1.5 * nbest.TOKENS_PER_SEC[lang] * 10


# ------------------------------------------------------------------ hallucination guard (CPU)

from types import SimpleNamespace  # noqa: E402

from ankahi import asr as asr_pkg  # noqa: E402
from ankahi.asr import guard, vad  # noqa: E402
from ankahi.asr.guard import Policy  # noqa: E402


@pytest.mark.parametrize("text,lang", [
    ("Uh-huh uh-huh", "en"), ("uh-huh. Uh-huh.", "en"), ("Um", "en"), ("Hmm, hmm.", "en"), ("mm-hmm", "en"), ("", "en"), ("...", "en"),
    ("Thanks for watching!", "en"), ("Subtitles by the Amara.org community", "en"), ("[Music]", "en"), ("(laughs)", "en"),
    ("हम्म", "hi"), ("हूँ हूँ", "hi"), ("उह", "hi"), ("Subtitles by Amara.org", "hi"), ("வீடியோவை பார்த்ததற்கு நன்றி", "ta"), ("ம்ம்", "ta"),
])
def test_hard_fillers_are_filler(text, lang):
    assert guard.is_filler(text, lang), text


@pytest.mark.parametrize("text,lang", [
    ("Hello my name is Dhruv Mathur", "en"), ("I want water", "en"), ("Uh, I want water", "en"), ("no more pain", "en"),
    ("मुझे पानी चाहिए", "hi"), ("हम्म मुझे पानी चाहिए", "hi"), ("எனக்கு தண்ணீர் வேண்டும்", "ta"),
])
def test_real_speech_is_not_filler(text, lang):
    assert not guard.is_filler(text, lang), text
    assert guard.filler_kind(text, lang) is None


@pytest.mark.parametrize("text,lang", [("Thank you.", "en"), ("Okay?", "en"), ("yes", "en"), ("हाँ", "hi"), ("ठीक है", "hi"), ("நன்றி", "ta")])
def test_backchannels_are_soft(text, lang):
    """Legitimate one-word answers ("yes", "thank you", "haan") are only filler when the decode is unconfident."""
    assert guard.filler_kind(text, lang) == "soft" and not guard.is_filler(text, lang)


def rh(text, score, cr=1.0):
    return SimpleNamespace(text=text, score=score, compression_ratio=cr)


def test_whisper_rules_on_synthetic_stats():
    p = Policy()
    assert guard.unreliable(-0.3, 1.5, 0.01, p) is None
    assert guard.unreliable(-0.3, 2.5, 0.01, p) == "compression"  # > 2.4
    assert guard.unreliable(-0.3, 2.4, 0.01, p) is None  # not >
    assert guard.unreliable(-1.3, 1.0, 0.01, p) == "low_logprob"  # lp_min -1.25 (Whisper: -1.0)
    assert guard.unreliable(-1.2, 1.0, 0.01, p) is None
    assert guard.unreliable(-1.2, 1.0, 0.9, p) == "no_speech"  # no_speech > 0.6 and lp < -1
    assert guard.unreliable(-0.5, 1.0, 0.9, p) is None  # confident text + high no_speech alone is not a drop
    assert guard.unreliable(-0.3, 2.5, 0.01, p, "ta") is None  # Indic scripts compress better: clean Tamil clip is 2.45
    assert guard.unreliable(-0.3, 3.3, 0.01, p, "hi") == "compression"
    assert guard.unreliable(-0.3, None, None, p) is None  # no stats: only the score rule applies
    assert guard.compression_ratio("hey " * 40) > 2.4 > guard.compression_ratio("Hello my name is Dhruv Mathur")


def test_screen_drops_fillers_and_unreliable_keeps_rest():
    p = Policy()
    raw = [rh("uh-huh uh-huh", -0.1), rh("I want water", -0.4), rh("I want wine", -1.4), rh("water " * 30, -0.2, 3.0)]
    kept, top_reason = asr_pkg.screen(raw, "en", 0.05, p)
    assert [h.text for h in kept] == ["I want water"] and top_reason == "filler"
    kept, top_reason = asr_pkg.screen([rh("uh-huh", -0.1), rh("uh huh", -0.2), rh("hmm", -0.3)], "en", 0.05, p)
    assert kept == [] and top_reason == "filler"
    kept, top_reason = asr_pkg.screen([rh("I want water", -0.4)], "en", 0.05, p)
    assert len(kept) == 1 and top_reason is None


def test_soft_backchannel_needs_confidence():
    p = Policy()
    assert asr_pkg.screen([rh("Thank you.", -0.1)], "en", 0.02, p)[0]  # confident: kept (legit "thank you")
    assert not asr_pkg.screen([rh("Thank you.", -0.6)], "en", 0.02, p)[0]  # unconfident: hallucination
    assert not asr_pkg.screen([rh("Thank you.", -0.1)], "en", 0.5, p)[0]  # likely no speech


# ------------------------------------------------------------------ biasing prompt (CPU)


def test_prompt_is_short_and_script_matched():
    t = guard.build_prompt_text("en", ["Dhruv Mathur", "Meera", "मीरा", "Dr Sharma"], "I want some water please")
    assert "मीरा" not in t and "Dhruv Mathur" in t and t.endswith("water please")
    assert guard.build_prompt_text("hi", ["Dhruv", "मीरा"], "मुझे पानी चाहिए") == "ध्रुव, मीरा. मुझे पानी चाहिए"  # Roman -> Devanagari
    assert guard.build_prompt_text("hi", ["Dhruv"], "I want water") == "ध्रुव"  # Latin context dropped, vocab kept
    assert guard.build_prompt_text("en", None, None) == ""
    assert guard.build_prompt_text("ta", ["மீரா"], None) == "மீரா"


def test_prompt_token_budget_and_dedupe():
    vocab = [f"Name{i}longword" for i in range(60)] + ["Meera", "meera"]
    ctx = " ".join(["word"] * 80)
    t = guard.build_prompt_text("en", vocab, ctx)
    assert len(t) // 3 <= guard.MAX_PROMPT_TOKENS + 6  # char-budget proxy, no tokenizer
    assert t.count("Meera") + t.count("meera") <= 1
    assert t.endswith("word")  # the END of the last turn survives truncation


def test_prompt_echo_is_stripped():
    pr = "Dhruv, Mathur. I want water"
    assert guard.strip_prompt_echo("Dhruv, Mathur. I want water", pr, "en") == ""  # whole output is the prompt
    assert guard.strip_prompt_echo("Dhruv, Mathur. I want water Hello there", pr, "en") == "Hello there"
    assert guard.strip_prompt_echo("Hello there Dhruv, Mathur. I want water", pr, "en") == "Hello there"
    assert guard.strip_prompt_echo("Dhruv", pr, "en") == "Dhruv"  # a single vocab word is legitimate
    assert guard.strip_prompt_echo("My name is Dhruv Mathur", pr, "en") == "My name is Dhruv Mathur"
    assert guard.strip_prompt_echo("anything", "", "en") == "anything"


class _ByteTok:
    """Byte-level fake tokenizer: ids < 100 map to byte pieces, ids >= 100 are special."""

    eos_token_id = 100

    def __init__(self, pieces):
        self.pieces = pieces  # id -> bytes

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(self.pieces[i] for i in ids if i < self.eos_token_id).decode("utf-8", errors="replace")


def test_word_conf_shape_and_min_aggregation():
    from math import log

    tok = _ByteTok({1: b" Hel", 2: b"lo", 3: b" Dh", 4: b"ruv", 5: b"."})
    ids, lps = [1, 2, 3, 4, 5, 100], [log(0.9), log(0.8), log(0.3), log(0.95), log(0.99), log(0.9)]
    wc = nbest.word_confidences(tok, ids, lps, "Hello Dhruv.")
    assert [w for w, _ in wc] == ["Hello", "Dhruv."] and len(wc) == len("Hello Dhruv.".split())
    assert wc[0][1] == pytest.approx(0.8, abs=1e-3) and wc[1][1] == pytest.approx(0.3, abs=1e-3)  # min over the word's tokens
    assert all(0.0 <= c <= 1.0 for _, c in wc)
    assert nbest.word_confidences(tok, ids, lps, "Hello there") is None  # text does not align -> None, never wrong


def test_word_conf_splits_multibyte_character_across_tokens():
    from math import log

    e = "म".encode()  # 3 bytes, split over 2 tokens
    tok = _ByteTok({1: e[:1], 2: e[1:] + b" ok"})
    wc = nbest.word_confidences(tok, [1, 2], [log(0.5), log(0.9)], "म ok")
    assert [w for w, _ in wc] == ["म", "ok"] and wc[0][1] == pytest.approx(0.5, abs=1e-3)


# ------------------------------------------------------------------ VAD trim (CPU)


def _speechlike(seconds, amp=0.1):
    t = np.arange(int(seconds * 16000)) / 16000
    return (amp * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def test_vad_rejects_silence_and_stationary_noise():
    rng = np.random.default_rng(0)
    assert vad.speech_span(np.zeros(3 * 16000, np.float32)) is None
    for sd in (0.002, 0.02):
        assert vad.speech_span(rng.normal(0, sd, 3 * 16000).astype(np.float32)) is None
    assert vad.trim_nonspeech(np.zeros(16000, np.float32))[0].size == 0


def test_vad_trims_leading_and_trailing_silence_even_for_quiet_voice():
    rng = np.random.default_rng(1)
    for amp in (0.1, 0.01):  # normal and very weak voice
        def floor(s):
            return rng.normal(0, 0.0005, int(s * 16000)).astype(np.float32)

        y = np.concatenate([floor(2.5), _speechlike(1.0, amp), floor(2.5)])
        out, span = vad.trim_nonspeech(y)
        assert span is not None and 1.4 <= span[0] <= 1.6 and 4.4 <= span[1] <= 4.6, (amp, span)  # speech 2.5-3.5 s + 1 s pad
        assert out.size < y.size * 0.6 and out.size >= 3 * 16000  # speech + padding kept in full


def test_vad_keeps_inner_pauses():
    z = np.zeros(8000, np.float32)
    y = np.concatenate([z, _speechlike(0.5), np.zeros(12000, np.float32), _speechlike(0.5), z])
    out, span = vad.trim_nonspeech(y)
    assert span is not None and out.size >= int(1.0 * 16000 + 12000)


# ------------------------------------------------------------------ transcribe() end to end (CPU, decoder stubbed)


def _stub_decoder(monkeypatch, hyps, ns=0.05):
    loaded = SimpleNamespace(model=None, processor=SimpleNamespace(tokenizer=None), spec=None)
    monkeypatch.setattr(asr_pkg.models, "get", lambda spec: loaded)
    monkeypatch.setattr(asr_pkg.adapters, "resolve", lambda u, m: None)
    monkeypatch.setattr(asr_pkg.adapters, "activate", lambda l, u, p: None)
    seen = {}

    def fake_decode(model, processor, audio, lang, n_best=5, num_beams=None, prompt_text=None, with_word_conf=True):
        seen["audio_s"], seen["prompt"] = audio.size / 16000, prompt_text
        return nbest.NBest([nbest.RawHyp(t, s, t, guard.compression_ratio(t), False) for t, s in hyps], ns, prompt_text or "")

    monkeypatch.setattr(asr_pkg, "decode_nbest_ex", fake_decode)
    return seen


def _speech_clip():
    return np.concatenate([np.zeros(40000, np.float32), _speechlike(2.0), np.zeros(40000, np.float32)])  # 7 s: 2.5 s, 2 s speech, 2.5 s


def test_transcribe_noise_never_loads_the_model(monkeypatch):
    def boom(spec):
        raise AssertionError("model must not load for a clip with no speech")

    monkeypatch.setattr(asr_pkg.models, "get", boom)
    res = asr_pkg.transcribe(np.random.default_rng(0).normal(0, 0.01, 48000).astype(np.float32), "en")
    assert res.no_speech and not res.reliable and res.reject_reason == "vad"
    assert [h.text for h in res.hypotheses] == [""] and res.hypotheses[0].score == guard.SENTINEL_SCORE


def test_transcribe_filler_only_gives_no_speech_and_didnt_catch(monkeypatch):
    from ankahi.correct import correct

    _stub_decoder(monkeypatch, [("Uh-huh uh-huh", -0.12), ("uh huh", -0.3), ("Uh-huh.", -0.4)])
    res = asr_pkg.transcribe(_speech_clip(), "en")
    assert res.no_speech and not res.reliable and res.reject_reason == "filler"
    assert res.hypotheses[0].text == ""
    c = correct(res)  # end to end through the corrector
    assert c.no_speech and c.sentence == "" and c.needs_confirm


def test_transcribe_promoted_beam_is_unreliable_and_trimmed(monkeypatch):
    seen = _stub_decoder(monkeypatch, [("uh-huh", -0.1), ("Hello my name is Dhruv", -0.5), ("Hello my name is Dhruv Mathur", -0.55)])
    res = asr_pkg.transcribe(_speech_clip(), "en", vocab=["Dhruv", "Mathur"], context="Hi doctor")
    assert not res.no_speech and not res.reliable and res.reject_reason == "filler"
    assert [h.rank for h in res.hypotheses] == [0, 1] and res.hypotheses[0].text == "Hello my name is Dhruv"
    assert seen["audio_s"] < 4.5 and res.speech_span_s is not None  # VAD trimmed 7 s -> ~4 s (speech + 1 s margin)
    assert seen["prompt"] == "Dhruv, Mathur. Hi doctor" == res.prompt_text


def test_short_utterance_gets_no_biasing_prompt(monkeypatch):
    seen = _stub_decoder(monkeypatch, [("water", -0.3)])
    short = np.concatenate([np.zeros(40000, np.float32), _speechlike(0.6), np.zeros(40000, np.float32)])
    res = asr_pkg.transcribe(short, "en", vocab=["Dhruv"], context="Hi doctor")
    assert seen["prompt"] is None and res.prompt_text is None  # single words: a prompt cost +4 pt WER on dev


def test_transcribe_clean_result_is_reliable_and_guard_can_be_disabled(monkeypatch):
    _stub_decoder(monkeypatch, [("I want water", -0.2), ("I want waiter", -0.6)])
    res = asr_pkg.transcribe(_speech_clip(), "en")
    assert res.reliable and not res.no_speech and res.reject_reason is None and res.prompt_text is None
    _stub_decoder(monkeypatch, [("uh-huh", -0.1)])
    off = asr_pkg.transcribe(_speech_clip(), "en", policy=Policy(enabled=False))
    assert off.hypotheses[0].text == "uh-huh" and not off.no_speech  # pre-guard behaviour on request


# ------------------------------------------------------------------ GPU: looping inputs

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# TORGO TRAIN/VAL single-word clips that looped before the guard ("rich, rich, rich ..." x222 words).
LOOP_CLIPS = [("F04", "F04_2_arrayMic_0154.wav"), ("M03", "M03_2_headMic_0092.wav"), ("M05", "M05_1_arrayMic_0115.wav")]


def _torgo_clips():
    """(audio, reference) for LOOP_CLIPS from TORGO train/val splits; [] if TORGO is not on disk."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import pandas as pd
    from asr_torgo_prep import SPLITS, load_audio

    out = []
    for spk, path in LOOP_CLIPS:
        f = SPLITS / f"{spk}_train.csv"
        if not f.exists():
            return []
        df = pd.read_csv(f, keep_default_na=False)
        df = df[df["path"] == path]
        assert len(df) == 1 and df["split"].iloc[0] in ("train", "val"), "loop clip must not be a test clip"
        out.append((load_audio(df.reset_index(drop=True))[0], df["transcription"].iloc[0]))
    return out


@gpu
def test_noise_does_not_loop():
    from ankahi.asr import transcribe

    rng = np.random.default_rng(0)
    for lang in ("en", "hi", "ta"):
        for sd in (0.002, 0.02):
            audio = rng.normal(0, sd, 8 * 16000).astype(np.float32)
            res = transcribe(audio, lang, n_best=5)
            for h in res.hypotheses:
                words = h.text.split()
                assert len(words) <= 20, (lang, sd, h.text[:200])
                assert collapse_loops(h.text) == " ".join(words), "a >3x repeat survived the guard"


@gpu
def test_torgo_train_word_does_not_loop():
    from ankahi.asr import transcribe

    clips = _torgo_clips()
    if not clips:
        pytest.skip("TORGO splits not on this machine")
    for audio, ref in clips:
        res = transcribe(audio, "en", n_best=5)
        for h in res.hypotheses:
            assert len(h.text.split()) <= 12, (ref, h.text[:200])


@gpu
def test_noise_is_didnt_catch_end_to_end():
    """3 s of noise (and silence) must come back as 'Didn't catch that', never a filler transcript."""
    from ankahi.asr import transcribe
    from ankahi.correct import correct

    rng = np.random.default_rng(3)
    for lang in ("en", "hi", "ta"):
        for audio in (rng.normal(0, 0.002, 48000), rng.normal(0, 0.02, 48000), np.zeros(48000)):
            res = transcribe(audio.astype(np.float32), lang)
            assert res.no_speech and not res.reliable and res.hypotheses[0].text == ""
            c = correct(res, backend="ollama")
            assert c.no_speech and c.sentence == "" and c.needs_confirm


@gpu
def test_word_conf_shape_on_real_decode():
    """Real decode of a synthetic-speech-like tone burst is not meaningful, so use a TORGO train clip."""
    from ankahi.asr import transcribe

    clips = _torgo_clips()
    if not clips:
        pytest.skip("TORGO splits not on this machine")
    res = transcribe(clips[0][0], "en", n_best=3, vocab=["Dhruv"], context="hello")
    if res.no_speech:
        assert res.hypotheses[0].text == ""
        return
    top = res.hypotheses[0]
    if top.word_conf is not None:
        assert [w for w, _ in top.word_conf] == top.text.split() and all(0.0 <= c <= 1.0 for _, c in top.word_conf)
    assert res.no_speech_prob is None or 0.0 <= res.no_speech_prob <= 1.0
    assert "Dhruv" not in top.text or top.text.count("Dhruv") <= 1  # prompt is not echoed


@gpu
def test_looping_torgo_clips_no_longer_loop_or_are_rejected():
    """Single-word TORGO train clips that looped ("rich" x222): now a short transcript (the real word) or a rejection."""
    from ankahi.asr import transcribe

    clips = _torgo_clips()
    if not clips:
        pytest.skip("TORGO splits not on this machine")
    for audio, ref in clips:
        res = transcribe(audio, "en", n_best=5)
        top = res.hypotheses[0].text
        assert res.no_speech or (0 < len(top.split()) <= 3 and not guard.is_filler(top, "en")), (ref, top)
        assert res.no_speech == (top == "")


def test_hindi_bias_uses_devanagari_forms():
    """Roman / English vocabulary reaches the hi decoder prompt as the Devanagari IndicWhisper would write it."""
    from ankahi.asr import bias_hi

    assert bias_hi.to_devanagari("washroom") == "वॉशरूम" and bias_hi.to_devanagari("Dr Sharma") == "डॉक्टर शर्मा"
    assert bias_hi.to_devanagari("Meera") == "मीरा" and bias_hi.to_devanagari("Dhruv") == "ध्रुव"  # no trailing halant
    assert bias_hi.to_devanagari("शिवा") == "शिवा"  # Devanagari passes through
    assert bias_hi.hi_vocab(["Meera", "मीरा", "phone", "Phone"]) == ["मीरा", "फ़ोन"]  # de-duplicated
    t = guard.build_prompt_text("hi", ["washroom", "Meera", "call"], None)
    assert t == "वॉशरूम, मीरा, कॉल" and not any(c.isascii() and c.isalpha() for c in t)
    # English prompts are untouched
    assert guard.build_prompt_text("en", ["Meera", "मीरा"], None) == "Meera"


def test_hindi_phrase_bank_terms_are_devanagari_loanwords(monkeypatch):
    from ankahi.asr import bias_hi

    terms = bias_hi.phrase_bank_terms()
    assert {"वॉशरूम", "टाइम", "कॉल", "डॉक्टर"} <= set(terms)
    assert all(bias_hi._DEV.search(t) and not bias_hi.has_latin(t) for t in terms)
    monkeypatch.setattr(guard, "HI_PHRASE_BIAS", True)
    t = guard.build_prompt_text("hi", ["Dhruv"], None)
    assert t.startswith("ध्रुव, ") and "वॉशरूम" in t
    monkeypatch.setattr(guard, "HI_PHRASE_BIAS", False)
    assert guard.build_prompt_text("hi", ["Dhruv"], None) == "ध्रुव"
