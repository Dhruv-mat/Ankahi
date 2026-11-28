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


def test_force_override_is_opt_in(tmp_path, monkeypatch):
    worse = _write(tmp_path, "worse", use_adapter=False)
    other = _write(tmp_path, "otherbase", use_adapter=False, base_model="openai/whisper-large-v3")
    monkeypatch.delenv("ANKAHI_ASR_FORCE_ADAPTERS", raising=False)
    assert adapters.resolve("worse", BASE, tmp_path) is None
    monkeypatch.setenv("ANKAHI_ASR_FORCE_ADAPTERS", "1")
    assert adapters.resolve("worse", BASE, tmp_path) == worse
    assert adapters.resolve("otherbase", BASE, tmp_path) is None  # base-model check still applies
    assert other.exists()


# ------------------------------------------------------------------ GPU

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _trained_adapter() -> Path | None:
    if not adapters.ADAPTER_DIR.exists():
        return None
    for d in sorted(adapters.ADAPTER_DIR.iterdir()):
        if (d / "adapter_model.safetensors").exists() and (d / "meta.json").exists():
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
