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
