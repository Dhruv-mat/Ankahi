"""ASR tests. Metric tests need no GPU; n-best tests need CUDA + models (skipped otherwise)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ankahi.asr.metrics import cer, normalize, oracle, wer
from ankahi.types import ASRResult, Hypothesis

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ metrics (CPU)


def test_normalize_en():
    assert normalize("  Hello,   WORLD! It's  fine.", "en") == "hello world its fine"


def test_normalize_hi_danda_and_nukta():
    assert normalize("मुझे पानी चाहिए। धन्यवाद॥", "hi") == "मुझे पानी चाहिए धन्यवाद"
    # precomposed फ़ (U+095E) vs फ + nukta vs plain फ all match
    assert normalize("फ़ल", "hi") == normalize("फ़ल", "hi") == normalize("फल", "hi")
    assert normalize("ज़रूरत", "hi") == "जरूरत"


def test_normalize_keeps_matras_ta():
    t = "எனக்கு தண்ணீர் வேண்டும்."
    assert normalize(t, "ta") == "எனக்கு தண்ணீர் வேண்டும்"


def test_normalize_nfc():
    assert normalize("café", "en") == normalize("café", "en")


def test_wer_cer_basic():
    assert wer("I need water", "i need water.", "en") == 0.0
    assert wer("I need water", "I need food", "en") == pytest.approx(1 / 3)
    assert cer("abcd", "abce", "en") == pytest.approx(0.25)
    assert wer("फ़ोन करो", "फोन करो।", "hi") == 0.0
    assert wer("", "", "en") == 0.0
    assert wer("", "noise", "en") == 1.0


def test_oracle_min_over_hyps():
    hyps = ["I need food", "I need water", "eye need water"]
    assert oracle(hyps, "I need water", "wer") == 0.0
    assert oracle(["a b c d", "a b x d"], "a b c e", "cer") == pytest.approx(cer("a b c e", "a b c d"))
    objs = [Hypothesis(text=t, score=-0.1 * i, rank=i) for i, t in enumerate(hyps)]
    assert oracle(objs, "I need water", wer) == 0.0
    with pytest.raises(ValueError):
        oracle([], "x")


# ------------------------------------------------------------------ input validation (CPU)


def test_rejects_long_and_bad_audio():
    from ankahi.asr import transcribe

    with pytest.raises(ValueError):
        transcribe(np.zeros(16000 * 31, dtype=np.float32), "en")
    with pytest.raises(ValueError):
        transcribe(np.zeros((2, 16000), dtype=np.float32), "en")
    with pytest.raises(ValueError):
        transcribe(np.zeros(16000, dtype=np.float32), "fr")


# ------------------------------------------------------------------ GPU n-best

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def smoke():
    sys.path.insert(0, str(ROOT / "scripts"))
    from asr_smoke_audio import ensure_smoke

    import soundfile as sf

    items = {}
    for it in ensure_smoke():
        items.setdefault(it["lang"], (sf.read(it["path"], dtype="float32")[0], it["reference"]))
    return items


def _check_wellformed(res: ASRResult, lang: str, n_best: int):
    assert res.lang == lang
    assert 1 <= len(res.hypotheses) <= n_best
    assert [h.rank for h in res.hypotheses] == list(range(len(res.hypotheses)))
    scores = [h.score for h in res.hypotheses]
    assert scores == sorted(scores, reverse=True)
    assert all(s <= 0 for s in scores)
    texts = [" ".join(h.text.split()) for h in res.hypotheses]
    assert len(set(texts)) == len(texts), "duplicates after whitespace normalisation"
    assert res.timing.stage == "asr" and res.timing.ms > 0
    assert res.adapter_id is None


@gpu
def test_nbest_en_distinct(smoke):
    from ankahi.asr import transcribe

    audio, ref = smoke["en"]
    res = transcribe(audio, "en", n_best=5)
    _check_wellformed(res, "en", 5)
    assert res.model_id == "openai/whisper-large-v3-turbo"
    from ankahi.asr.metrics import normalize

    keys = [normalize(h.text, "en") for h in res.hypotheses]
    assert len(keys) == len(set(keys)), "hypotheses must be lexically distinct, not punctuation variants"
    assert oracle(res.hypotheses, ref, "wer") < 0.2

    # Clean read speech may have only one lexical reading; degraded speech must not.
    rng = np.random.default_rng(0)
    degraded = (audio * 0.15 + rng.normal(0, 0.02, audio.shape)).astype(np.float32)
    from ankahi.asr.guard import Policy

    # n-best structure test: guard off (the guard may legitimately reject unreliable degraded hypotheses)
    res = transcribe(degraded, "en", n_best=5, policy=Policy(enabled=False))
    assert len(res.hypotheses) > 1, "degraded audio must yield >1 lexically distinct hypothesis"


@gpu
@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_nbest_indic_runs(smoke, lang):
    from ankahi.asr import transcribe

    audio, _ = smoke[lang]
    res = transcribe(audio, lang, n_best=5)
    _check_wellformed(res, lang, 5)
    assert "indicwhisper" in res.model_id
    assert res.hypotheses[0].text.strip()
    print(json.dumps(res.model_dump(), ensure_ascii=False)[:400])


@gpu
def test_single_model_resident(smoke):
    from ankahi.asr import models, transcribe

    transcribe(smoke["en"][0], "en", n_best=2)
    assert models.current().spec.key == "turbo"
    transcribe(smoke["ta"][0], "ta", n_best=2)
    assert models.current().spec.key == "indicwhisper-ta"
