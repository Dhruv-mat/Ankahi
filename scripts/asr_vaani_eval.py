"""Base vs adapter WER/CER on the Vaani dev split (speaker-disjoint), production decoder.

    py -3.11 -m uv run python scripts/asr_vaani_eval.py --adapter VAANI_HI --n 150 [--write-meta]

Not a headline metric (Vaani is read-aloud-style spontaneous speech from healthy speakers).
--write-meta writes data/adapters/<adapter>/meta.json (use_adapter by the fallback rule) when a
training run was cut before its own final evaluation. Results go to logs/vaani_eval.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import soundfile as sf  # noqa: E402

from asr_lora_train import VAANI_MANIFEST, decode_score, manifest_split  # noqa: E402
from ankahi.asr import adapters  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="VAANI_HI")
    ap.add_argument("--compare", nargs="*", default=[], help="extra adapters scored on the same clips (base decoded once), no meta written")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--write-meta", action="store_true")
    a = ap.parse_args()
    df = manifest_split(VAANI_MANIFEST, "dev").iloc[: a.n].reset_index(drop=True)
    audio = [sf.read(w, dtype="float32")[0] for w in df["wav"]]
    mins = sum(len(x) for x in audio) / 16000 / 60
    adir = adapters.adapter_path(a.adapter)
    res = {"n": len(df), "dev_minutes": round(mins, 1), "adapter": a.adapter}
    for key, d, nm in (("base", None, None), ("adapter", adir, a.adapter + "_val")):
        t0 = time.time()
        res[key] = decode_score("indicwhisper-hi", "hi", df, audio, d, nm)
        res[key]["decode_s"] = round(time.time() - t0, 1)
        print(key, res[key], flush=True)
    for nm in a.compare:
        t0 = time.time()
        res[nm] = decode_score("indicwhisper-hi", "hi", df, audio, adapters.adapter_path(nm), nm + "_val")
        res[nm]["decode_s"] = round(time.time() - t0, 1)
        print(nm, res[nm], flush=True)
    out = "vaani_eval.json" if not a.compare else "vaani_eval_compare.json"
    (ROOT / "logs" / out).write_text(json.dumps(res, indent=2))
    if a.write_meta:
        ck = ROOT / "logs" / "lora" / a.adapter / "train_log.jsonl"
        recs = [json.loads(x) for x in ck.read_text().splitlines()] if ck.exists() else []
        vals = [r["val_loss"] for r in recs if r.get("val_loss") is not None]
        meta = {
            "user_id": a.adapter, "base_model": "ai4bharat/indicwhisper-medium-hi", "language": "hi",
            "use_adapter": adapters.decide(res["base"]["wer"], res["adapter"]["wer"]),
            "rule": f"use_adapter = adapter_dev_wer <= base_dev_wer on first {len(df)} dev clips of data/vaani/manifest.csv (speaker-disjoint)",
            "base_val_wer": res["base"]["wer"], "lora_val_wer": res["adapter"]["wer"],
            "base_val_cer": res["base"]["cer"], "lora_val_cer": res["adapter"]["cer"],
            "init_val_loss": vals[0] if vals else None, "best_val_loss": min(vals) if vals else None,
            "steps": recs[-1]["step"] if recs else None, "stop": "wall cap 85 min",
            "train_data": "Vaani Hindi (ARTPARK-IISc/Vaani-transcription-part, CC-BY-4.0) 4.5 h, 3437 utts, 766 speaker tokens",
            "val_data": "Vaani Hindi dev 25.2 min, 208 utts, 129 speaker tokens (disjoint from train)",
            "encoder_layers": 12, "rank": 16, "alpha": 32, "dropout": 0.05, "lr": 3e-4, "batch_size": 8,
            "target_modules": "encoder layers 0..11: self_attn q/k/v/out_proj + fc1/fc2 (decoder frozen)",
            "spec_augment": "2x freq<=15, 2x time<=40 (speech region), p=0.8",
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        (adir / "meta.json").write_text(json.dumps(meta, indent=2))
        (adir / "ckpt.pt").unlink(missing_ok=True)
        print("meta written, use_adapter =", meta["use_adapter"])


if __name__ == "__main__":
    main()
