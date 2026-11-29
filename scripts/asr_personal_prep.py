"""Build the personal LoRA training manifest from the user's recorded Personalise takes.

    py -3.11 -m uv run python scripts/asr_personal_prep.py

Reads eval/personal_manifest.csv (recorded takes) + eval/personal_sentences.csv (the FIXED, pre-chosen
`split` column: train / test). Output data/personal/lora_manifest.csv (gitignored) with:
  split=train : recorded takes of split=train sentences, minus a seeded validation carve-out
  split=dev   : the carve-out (early stopping + the use_adapter decision; taken from TRAIN sentences only)
  split=test  : recorded takes of split=test sentences, NEVER trained on or used for early stopping
The carve-out is whole sentences (a take of the same sentence never lands in both train and dev).
Hindi labels are cleaned with the same normaliser as the Vaani stage-1 data so Vaani+personal is consistent;
English labels are kept as written (the turbo model's native casing/punctuation); scoring always normalises.
Prints counts and minutes only (no audio, no text leaves data/).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi.asr.metrics import normalize  # noqa: E402

OUT = ROOT / "data" / "personal" / "lora_manifest.csv"
VAL_FRAC = 0.2
SEED = 7


def build() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "eval" / "personal_manifest.csv", keep_default_na=False)
    s = pd.read_csv(ROOT / "eval" / "personal_sentences.csv", keep_default_na=False).set_index("id")
    m = m[(m["style"] == "mumbled") & m["path"].map(lambda p: (ROOT / p).exists())].copy()
    m["split"] = [s.loc[i, "split"] for i in m["sentence_id"]]
    m["wav"] = m["path"]
    m["transcript"] = [normalize(r, "hi") if l == "hi" else r for r, l in zip(m["reference"], m["lang"])]
    rng = np.random.default_rng(SEED)
    for lang in ("hi", "en"):
        sel = m[(m["lang"] == lang) & (m["split"] == "train")]
        sents = sorted(sel["sentence_id"].unique())
        n_val = max(5, round(VAL_FRAC * len(sents)))  # >= 5 clips so the val signal is not a single clip
        val = set(rng.choice(sents, size=n_val, replace=False))
        m.loc[sel.index[sel["sentence_id"].isin(val)], "split"] = "dev"
    return m[["wav", "transcript", "split", "lang", "sentence_id", "reference", "duration_s"]]


def main() -> None:
    m = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT, index=False)
    for lang in ("hi", "en"):  # the trainer reads one language per manifest
        m[m["lang"] == lang].to_csv(OUT.with_name(f"lora_manifest_{lang}.csv"), index=False)
    g = m.groupby(["lang", "split"])["duration_s"].agg(["count", "sum"])
    g["minutes"] = (g["sum"] / 60).round(2)
    print(g[["count", "minutes"]].to_string())
    print("sentence overlap train/dev/test:", {
        l: [len(set(m[(m.lang == l) & (m.split == a)].sentence_id) & set(m[(m.lang == l) & (m.split == b)].sentence_id)) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))]
        for l in ("hi", "en")})


if __name__ == "__main__":
    main()
