"""Exact LoRA seed averaging (eval/lora_avg.py) and train-set augmentation (scripts/asr_lora_train.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from eval.lora_avg import average_adapters

KEY = "base_model.model.model.encoder.layers.0.fc1"


def _write(d: Path, A, B, r=4, alpha=8):
    d.mkdir(parents=True)
    save_file({f"{KEY}.lora_A.weight": A, f"{KEY}.lora_B.weight": B}, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "target_modules": "x", "use_rslora": False}))
    (d / "meta.json").write_text(json.dumps({"base_model": "b", "use_adapter": False}))


def test_average_is_exact_mean_of_deltas(tmp_path):
    g = torch.Generator().manual_seed(0)
    pairs = [(torch.randn(4, 6, generator=g), torch.randn(5, 4, generator=g)) for _ in range(3)]
    srcs = []
    for i, (A, B) in enumerate(pairs):
        _write(tmp_path / f"s{i}", A, B)
        srcs.append(tmp_path / f"s{i}")
    meta = average_adapters(srcs, tmp_path / "avg")
    sd = load_file(str(tmp_path / "avg" / "adapter_model.safetensors"))
    cfg = json.loads((tmp_path / "avg" / "adapter_config.json").read_text())
    assert cfg["r"] == 12 and meta["rank"] == 12 and meta["use_adapter"] is True
    scale_src, scale_avg = 8 / 4, cfg["lora_alpha"] / cfg["r"]
    delta = scale_avg * sd[f"{KEY}.lora_B.weight"] @ sd[f"{KEY}.lora_A.weight"]
    want = sum(scale_src * B @ A for A, B in pairs) / 3
    assert torch.allclose(delta, want, atol=1e-5)


def test_average_rejects_mismatched(tmp_path):
    _write(tmp_path / "a", torch.zeros(4, 6), torch.zeros(5, 4))
    _write(tmp_path / "b", torch.zeros(8, 6), torch.zeros(5, 8), r=8, alpha=16)
    with pytest.raises(ValueError):
        average_adapters([tmp_path / "a", tmp_path / "b"], tmp_path / "o")


def test_augment_audio_three_speeds():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from asr_lora_train import augment_audio

    a = (0.1 * np.sin(np.arange(16000) / 5)).astype(np.float32)
    out, texts = augment_audio([a], ["hello"], seed=1)
    assert texts == ["hello"] * 3 and len(out) == 3
    n = sorted(len(x) for x in out)
    assert abs(n[0] - 16000 * 10 / 11) < 5 and n[1] == 16000 and abs(n[2] - 16000 * 10 / 9) < 5  # 1.1x, 1.0x, 0.9x
    assert all(x.dtype == np.float32 and np.abs(x).max() <= 1 for x in out)
