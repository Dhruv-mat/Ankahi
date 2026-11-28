"""Fetch calibration / dev material for the repetition-length guard (TRAIN / VALIDATION splits only).

    py -3.11 -m uv run python scripts/asr_guard_data.py

* FLEURS *train* split (hi_in, en_us, ta_in): first N_TRAIN utterances -> duration + raw reference
  only (used to calibrate tokens/second). Never the FLEURS test split (that is the eval set).
* FLEURS *validation* split: first N_DEV utterances of 3-12 s -> wav files under data/asr_guard/dev/
  (dev decoding material for choosing repetition settings).
Output (gitignored): data/asr_guard/fleurs_train_stats.json, data/asr_guard/dev/<lang>_<k>.wav + dev.json
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "asr_guard"
CONFIGS = {"hi": "hi_in", "en": "en_us", "ta": "ta_in"}
SR = 16000
N_TRAIN, N_DEV = 300, 20


def load(audio: dict) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def main() -> None:
    from datasets import Audio, load_dataset

    (OUT / "dev").mkdir(parents=True, exist_ok=True)
    stats, dev = {}, []
    for lang, cfg in CONFIGS.items():
        ds = load_dataset("google/fleurs", cfg, split="train", streaming=True).cast_column("audio", Audio(decode=False))
        rows = []
        for ex in ds:
            dur = len(load(ex["audio"])) / SR
            if dur > 30:
                continue
            rows.append({"dur": round(dur, 3), "ref": ex["raw_transcription"]})
            if len(rows) >= N_TRAIN:
                break
        stats[lang] = rows
        print(lang, "train", len(rows), flush=True)
        ds = load_dataset("google/fleurs", cfg, split="validation", streaming=True).cast_column("audio", Audio(decode=False))
        seen, k = set(), 0
        for ex in ds:
            if ex["id"] in seen:
                continue
            x = load(ex["audio"])
            if not (3.0 <= len(x) / SR <= 12.0):
                continue
            seen.add(ex["id"])
            rel = f"data/asr_guard/dev/{lang}_{k:02d}.wav"
            sf.write(ROOT / rel, x, SR, subtype="PCM_16")
            dev.append({"clip_id": f"{lang}_{k:02d}", "lang": lang, "path": rel, "reference": ex["raw_transcription"]})
            k += 1
            if k >= N_DEV:
                break
        print(lang, "dev", k, flush=True)
    (OUT / "fleurs_train_stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    (OUT / "dev" / "dev.json").write_text(json.dumps(dev, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
