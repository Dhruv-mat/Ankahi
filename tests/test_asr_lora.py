"""Per-user LoRA adapter tests (M5).

CPU: fallback rule + adapter resolution from meta.json.
GPU: transcribe(user_id=...) uses a trained adapter from data/adapters/ (skipped if
none has been trained yet) and falls back to base when meta says so.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ankahi.asr import adapters


@pytest.fixture(autouse=True)
def _no_forced_adapters(monkeypatch):
    # eval/cv_personal.py sets ANKAHI_ASR_FORCE_ADAPTERS=1 at import (pulled in by test_asr_cv); isolate.
    monkeypatch.delenv("ANKAHI_ASR_FORCE_ADAPTERS", raising=False)

BASE = "openai/whisper-large-v3-turbo"


def _write(root: Path, uid: str, **meta) -> Path:
    d = root / uid
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text("{}")
    (d / "meta.json").write_text(json.dumps({"user_id": uid, "base_model": BASE, **meta}))
    return d


def test_decide_rule():
    assert adapters.decide(0.50, 0.30) is True
    assert adapters.decide(0.30, 0.30) is True  # ties keep the adapter
    assert adapters.decide(0.30, 0.31) is False


def test_resolve_meta(tmp_path):
    good = _write(tmp_path, "good", use_adapter=True)
    _write(tmp_path, "worse", use_adapter=False)
    _write(tmp_path, "otherbase", use_adapter=True, base_model="openai/whisper-large-v3")
    assert adapters.resolve("good", BASE, tmp_path) == good
    assert adapters.resolve("worse", BASE, tmp_path) is None
    assert adapters.resolve("otherbase", BASE, tmp_path) is None
    assert adapters.resolve("missing", BASE, tmp_path) is None
    assert adapters.resolve(None, BASE, tmp_path) is None
    assert adapters.resolve("../etc", BASE, tmp_path) is None
    with pytest.raises(ValueError):
        adapters.adapter_path("a/b")


def test_alias_by_base_model(tmp_path):
    good = _write(tmp_path, "REAL_HI", use_adapter=True)
    _write(tmp_path, "REAL_BAD", use_adapter=False)
    d = tmp_path / "me"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"user_id": "me", "alias_by_base_model": {BASE: "REAL_HI", "other/base": "REAL_BAD", "x/y": "../etc"}}))
    assert adapters.effective_id("me", BASE, tmp_path) == "REAL_HI"
    assert adapters.resolve(adapters.effective_id("me", BASE, tmp_path), BASE, tmp_path) == good
    bad = adapters.effective_id("me", "other/base", tmp_path)
    assert bad == "REAL_BAD" and adapters.resolve(bad, "other/base", tmp_path) is None  # target's own fallback rule applies
    assert adapters.effective_id("me", "x/y", tmp_path) == "me"  # unsafe alias target ignored
    assert adapters.effective_id("me", "no/alias", tmp_path) == "me"
    assert adapters.effective_id("../etc", BASE, tmp_path) == "../etc"
    assert adapters.effective_id(None, BASE, tmp_path) is None


def test_force_override_is_opt_in(tmp_path, monkeypatch):
    worse = _write(tmp_path, "worse", use_adapter=False)
    other = _write(tmp_path, "otherbase", use_adapter=False, base_model="openai/whisper-large-v3")
    monkeypatch.delenv("ANKAHI_ASR_FORCE_ADAPTERS", raising=False)
    assert adapters.resolve("worse", BASE, tmp_path) is None
    monkeypatch.setenv("ANKAHI_ASR_FORCE_ADAPTERS", "1")
    assert adapters.resolve("worse", BASE, tmp_path) == worse
    assert adapters.resolve("otherbase", BASE, tmp_path) is None  # base-model check still applies
    assert other.exists()


# ------------------------------------------------------------------ Vaani stage-1 / lower-encoder recipe


def _scripts():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_lower_encoder_target_regex():
    import re

    _scripts()
    from asr_lora_train import lower_encoder_targets

    rx = re.compile(lower_encoder_targets(12))
    full = "base_model.model.model.encoder.layers.{}.{}"
    for i in (0, 5, 11):
        for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"):
            assert rx.fullmatch(full.format(i, m)), (i, m)
    for i in (12, 13, 23):  # upper encoder layers stay frozen
        assert not rx.fullmatch(full.format(i, "self_attn.q_proj"))
    assert not rx.fullmatch("model.decoder.layers.3.self_attn.q_proj")  # decoder frozen
    assert not rx.fullmatch("model.decoder.layers.3.encoder_attn.q_proj")
    assert not rx.fullmatch("model.encoder.layers.1.self_attn_layer_norm")
    assert not re.compile(lower_encoder_targets(12, ffn=False)).fullmatch(full.format(2, "fc1"))
    # layer 1 must not match "layers.10"-style prefixes
    assert not re.compile(lower_encoder_targets(2)).fullmatch(full.format(10, "fc1"))


def test_vaani_clean_transcript():
    _scripts()
    from asr_vaani_prep import clean_transcript as c

    raw = "<noise> दीवारों का रंग [breathing] बहुत सारे लाइटो {lights} से <pause> सजाया गया है। </noise>"
    assert c(raw) == "दीवारों का रंग बहुत सारे लाइटो से सजाया गया है"
    assert c("ब्लू कलर {blue colour} का है [lip_smack]") == "ब्लू कलर का है"
    assert c("ये चित्र में [unintelligible] है") is None  # incomplete transcript
    assert c("उसेक --") is None  # truncated
    assert c("hello world यह है") is None  # leftover Latin
    assert c("एक") is None  # too short
    assert c("फ़ोटो में पानी है") == "फोटो में पानी है"  # normalize('hi') strips nukta


def test_manifest_split_and_speaker(tmp_path):
    import pandas as pd

    _scripts()
    from asr_lora_train import manifest_split
    from asr_vaani_prep import speaker_of

    m = pd.DataFrame({"path": ["a.wav", "b.wav", "c.wav"], "split": ["train", "dev", "train"], "transcript": ["x y", "z w", "u v"]})
    f = tmp_path / "m.csv"
    m.to_csv(f, index=False)
    tr = manifest_split(f, "train")
    assert list(tr["transcription"]) == ["x y", "u v"] and all(Path(p).is_absolute() for p in tr["wav"])
    assert len(manifest_split(f, "dev")) == 1
    assert speaker_of("IISc_VaaniProject_S_Goa_NorthSouthGoa_147761_13459160_NorthSouthGoa-SPECIFIC_00887_0_8472.wav") == "147761"
    assert speaker_of("IISc_VaaniProject_M_Chhattisgarh_Sukma_Simr23823_1552530000_GENERIC_0938_501_7224.wav") == "Simr23823"


# ------------------------------------------------------------------ GPU

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _trained_adapter() -> Path | None:
    if not adapters.ADAPTER_DIR.exists():
        return None
    for d in sorted(adapters.ADAPTER_DIR.iterdir()):
        if (d / "adapter_model.safetensors").exists() and (d / "meta.json").exists():
            if json.loads((d / "meta.json").read_text()).get("base_model") == BASE:  # en/turbo adapters only
                return d
    return None


@pytest.fixture(scope="module")
def clip():
    root = Path(__file__).resolve().parents[1]
    import sys

    sys.path.insert(0, str(root / "scripts"))
    from asr_smoke_audio import ensure_smoke

    import soundfile as sf

    for it in ensure_smoke():
        if it["lang"] == "en":
            return sf.read(it["path"], dtype="float32")[0]
    pytest.skip("no en smoke clip")


@gpu
def test_adapter_load_and_fallback(tmp_path, monkeypatch, clip):
    src = _trained_adapter()
    if src is None:
        pytest.skip("no trained adapter in data/adapters (run scripts/asr_lora_train.py)")
    from ankahi.asr import models, transcribe

    meta = json.loads((src / "meta.json").read_text())
    root = tmp_path / "adapters"
    for uid, use in (("t_use", True), ("t_fallback", False)):
        shutil.copytree(src, root / uid)
        (root / uid / "meta.json").write_text(json.dumps({**meta, "user_id": uid, "use_adapter": use}))
    monkeypatch.setattr(adapters, "ADAPTER_DIR", root)

    base = transcribe(clip, "en", n_best=3)
    assert base.adapter_id is None

    res = transcribe(clip, "en", user_id="t_use", n_best=3)
    assert res.adapter_id == "t_use"
    assert res.model_id == BASE and res.hypotheses[0].text.strip()
    loaded = models.current()
    assert "t_use" in loaded.adapters

    fb = transcribe(clip, "en", user_id="t_fallback", n_best=3)
    assert fb.adapter_id is None
    assert "t_fallback" not in loaded.adapters  # never even loaded

    unknown = transcribe(clip, "en", user_id="nobody", n_best=3)
    assert unknown.adapter_id is None

    # Back to base after an adapter call: identical to the first base decode.
    again = transcribe(clip, "en", n_best=3)
    assert again.adapter_id is None
    assert [h.text for h in again.hypotheses] == [h.text for h in base.hypotheses]
    assert models.current() is loaded  # still one resident model


@gpu
def test_hindi_ignores_en_adapter(monkeypatch, tmp_path):
    """An adapter trained on turbo (en) must not be applied to the hi model."""
    src = _trained_adapter()
    if src is None:
        pytest.skip("no trained adapter")
    meta = json.loads((src / "meta.json").read_text())
    assert adapters.resolve(src.name, "ai4bharat/indicwhisper-medium-hi") is None
    assert meta["base_model"] == BASE
    assert np.isfinite(meta["base_val_wer"]) and np.isfinite(meta["lora_val_wer"])
    assert meta["use_adapter"] == adapters.decide(meta["base_val_wer"], meta["lora_val_wer"])
