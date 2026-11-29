"""Exact weight averaging of LoRA adapters trained with different seeds (same base, same target modules).

Averaging lora_A and lora_B separately is NOT the mean of the weight updates (B·A is bilinear). Instead the
mean update  (1/n) * sum_i s * B_i A_i  is represented exactly by one LoRA of rank n*r:
    A' = concat_rows(A_1..A_n)            (n*r, in)
    B' = concat_cols(B_1..B_n) / n        (out, n*r)
with the PEFT scaling kept equal (alpha' = n*alpha for plain LoRA, alpha*sqrt(n) for rsLoRA).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


def average_adapters(srcs: list[Path], out: Path) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    if len(srcs) < 2:
        raise ValueError("need >= 2 adapters to average")
    cfgs = [json.loads((s / "adapter_config.json").read_text(encoding="utf-8")) for s in srcs]
    c0 = cfgs[0]
    for c in cfgs[1:]:
        for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path", "use_rslora", "use_dora"):
            if c.get(k) != c0.get(k):
                raise ValueError(f"adapters differ in {k}: {c.get(k)} vs {c0.get(k)}")
    if c0.get("use_dora") or c0.get("rank_pattern") or c0.get("alpha_pattern"):
        raise ValueError("DoRA / rank_pattern / alpha_pattern not supported")
    sds = [load_file(str(s / "adapter_model.safetensors")) for s in srcs]
    keys = set(sds[0])
    if any(set(sd) != keys for sd in sds[1:]):
        raise ValueError("adapters have different tensor keys")
    n = len(srcs)
    new: dict[str, torch.Tensor] = {}
    for k in sorted(keys):
        if ".lora_A." in k:
            new[k] = torch.cat([sd[k] for sd in sds], dim=0).contiguous()
        elif ".lora_B." in k:
            new[k] = (torch.cat([sd[k].float() for sd in sds], dim=1) / n).to(sds[0][k].dtype).contiguous()
        else:
            raise ValueError(f"unexpected tensor {k}")
    out.mkdir(parents=True, exist_ok=True)
    save_file(new, str(out / "adapter_model.safetensors"))
    cfg = dict(c0)
    cfg["r"] = n * c0["r"]
    cfg["lora_alpha"] = c0["lora_alpha"] * (math.sqrt(n) if c0.get("use_rslora") else n)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    meta = json.loads((srcs[0] / "meta.json").read_text(encoding="utf-8"))
    meta.update({"use_adapter": True, "rank": cfg["r"], "averaged_from": [str(s) for s in srcs],
                 "rule": f"exact mean of {n} seed adapters' LoRA deltas (rank {n}x{c0['r']})"})
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if (srcs[0] / "README.md").exists():
        shutil.copy(srcs[0] / "README.md", out / "README.md")
    meta["rank"] = cfg["r"]
    return meta
