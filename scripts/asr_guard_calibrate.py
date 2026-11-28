"""Calibrate Whisper tokens/second per language for the n-best length cap (ankahi/asr/nbest.py).

    py -3.11 -m uv run python scripts/asr_guard_calibrate.py

Material (TRAIN / VALIDATION-style only; never the user's real clips, FLEURS test or TORGO test):
  * FLEURS train split (fetched by scripts/asr_guard_data.py): reference text + clip duration, hi/en/ta
  * TORGO train+val rows of the dysarthric speakers (en): reference text + clip duration
Tokens = len(tokenizer.encode(reference)) + 1 (EOS), with each default model's own tokenizer
(turbo for en, IndicWhisper for hi/ta) and, for comparison, the large-v3 tokenizer.
Writes logs/asr_guard_calibration.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ankahi.asr import models  # noqa: E402

STATS = ROOT / "data" / "asr_guard" / "fleurs_train_stats.json"
SPLITS = ROOT / "data" / "torgo" / "splits"


def tokenizers() -> dict[str, object]:
    from transformers import WhisperTokenizer

    out = {
        "turbo": WhisperTokenizer.from_pretrained(models.REGISTRY["turbo"].model_id, cache_dir=models.HF_CACHE),
        "large-v3": WhisperTokenizer.from_pretrained(models.REGISTRY["large-v3"].model_id, cache_dir=models.HF_CACHE),
    }
    for lang in ("hi", "ta"):
        out[f"indicwhisper-{lang}"] = WhisperTokenizer.from_pretrained(models.ensure_indicwhisper(lang))
    return out


def summarise(tok, rows: list[tuple[float, str]]) -> dict:
    n_tok = np.array([len(tok.encode(t, add_special_tokens=False)) + 1 for _, t in rows], dtype=float)
    dur = np.array([d for d, _ in rows], dtype=float)
    rate = n_tok / dur
    return {
        "n_clips": len(rows),
        "total_minutes": round(dur.sum() / 60, 1),
        "tok_per_s": {k: round(float(np.percentile(rate, q)), 2) for k, q in
                      (("p50", 50), ("p90", 90), ("p99", 99), ("p100", 100))},
        "tokens_per_char": round(float(n_tok.sum() / max(1, sum(len(t) for _, t in rows))), 3),
        "max_tokens": int(n_tok.max()),
    }


def main() -> None:
    toks = tokenizers()
    fl = json.loads(STATS.read_text(encoding="utf-8"))
    torgo = []
    for f in sorted(SPLITS.glob("*_train.csv")):
        d = pd.read_csv(f, keep_default_na=False)
        d = d[d["split"].isin(["train", "val"]) & (d["duration"] > 0)]
        torgo += list(zip(d["duration"].astype(float), d["transcription"].astype(str)))
    res: dict = {}
    for lang, tk in (("en", "turbo"), ("hi", "indicwhisper-hi"), ("ta", "indicwhisper-ta")):
        rows = [(r["dur"], r["ref"]) for r in fl[lang]]
        res[lang] = {"model_tokenizer": tk, "fleurs_train": summarise(toks[tk], rows)}
        res[lang]["large-v3_tokenizer_fleurs_train"] = summarise(toks["large-v3"], rows)
        if lang == "en":
            res[lang]["torgo_train_val"] = summarise(toks[tk], torgo)
            res[lang]["pooled"] = summarise(toks[tk], rows + torgo)
    res["same_vocab_turbo_vs_large_v3"] = toks["turbo"].get_vocab() == toks["large-v3"].get_vocab()
    res["same_vocab_indic_vs_large_v3"] = {l: toks[f"indicwhisper-{l}"].get_vocab() == toks["large-v3"].get_vocab() for l in ("hi", "ta")}
    out = ROOT / "logs" / "asr_guard_calibration.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
