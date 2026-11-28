"""TORGO (abnerh/TORGO-database HF mirror) prep for M5 LoRA personalisation.

    py -3.11 -m uv run python scripts/asr_torgo_prep.py

- Loads data/torgo/data/*.parquet (columns: audio{bytes,path}, transcription,
  speech_status, gender, duration, severity). Speaker id and mic come from the file
  name, e.g. ``F03_2_arrayMic_0123.wav`` -> spk F03, mic arrayMic.
- Keeps dysarthric speakers only; drops empty / invalid transcripts and clips > 30 s.
- Per speaker: split by UNIQUE NORMALISED PROMPT TEXT (~80/20, seed 1234) so no
  prompt appears in both train and test (TORGO repeats words a lot, and the array and
  head mic record the same utterance). 10% of train *texts* become validation
  (early stopping + adapter fallback decision). Never the test split.
- Manifests reference the audio by (parquet file, row) so no wav files are written.
  ``load_audio(df)`` decodes and resamples to 16 kHz mono float32.

Licence: TORGO is free for academic (non-profit) use only; cite Rudzicz et al. 2012.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi.asr.metrics import normalize  # noqa: E402

TORGO = ROOT / "data" / "torgo"
PARQUETS = sorted((TORGO / "data").glob("train-*.parquet"))
SPLITS = TORGO / "splits"
SR = 16000
MAX_S = 30.0
SEED = 1234
TEST_FRAC = 0.2
VAL_FRAC = 0.1
# Speakers trained in M5 (see docs/asr-notes.md "M5 LoRA" for the rationale).
CHOSEN = ["F03", "M01"]


def load_meta() -> pd.DataFrame:
    rows = []
    for f in PARQUETS:
        t = pq.read_table(f, columns=["audio", "transcription", "speech_status", "gender", "duration", "severity"])
        d = t.drop(["audio"]).to_pandas()
        d["path"] = t.column("audio").combine_chunks().field("path").to_pylist()
        d["parquet"] = f.name
        d["row"] = np.arange(len(d))
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    parts = df["path"].str.replace(".wav", "", regex=False).str.split("_")
    df["spk"] = parts.str[0]
    df["session"] = parts.str[1]
    df["mic"] = parts.str[2]
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {"total": len(df)}
    df = df[df["speech_status"] != "healthy"].copy()
    stats["dysarthric"] = len(df)
    df["transcription"] = df["transcription"].fillna("").str.strip()
    df["text_key"] = df["transcription"].map(lambda t: normalize(t, "en"))
    bad = (df["text_key"] == "") | df["transcription"].str.contains(r"\[|\]|\.jpg|xxx", regex=True, case=False)
    bad |= ~df["text_key"].str.contains(r"[a-z]", regex=True)
    stats["dropped_bad_text"] = int(bad.sum())
    df = df[~bad]
    long = df["duration"] > MAX_S
    stats["dropped_over_30s"] = int(long.sum())
    df = df[~long & (df["duration"] > 0.1)]
    stats["kept"] = len(df)
    return df, stats


def split_speaker(d: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    texts = np.array(sorted(d["text_key"].unique()))
    rng.shuffle(texts)
    n_test = int(round(TEST_FRAC * len(texts)))
    test_t = set(texts[:n_test])
    rest = texts[n_test:]
    n_val = max(1, int(round(VAL_FRAC * len(rest))))
    val_t = set(rest[:n_val])
    d = d.copy()
    d["split"] = np.where(d["text_key"].isin(test_t), "test", np.where(d["text_key"].isin(val_t), "val", "train"))
    return d


def cap_minutes(d: pd.DataFrame, minutes: float, seed: int = SEED) -> pd.DataFrame:
    """Random subset of rows (train split) totalling <= `minutes` of audio."""
    d = d.sample(frac=1.0, random_state=seed)
    keep = d["duration"].cumsum() <= minutes * 60
    return d[keep]


def load_audio(df: pd.DataFrame) -> list[np.ndarray]:
    """Decode manifest rows -> list of 16 kHz mono float32 arrays (same order)."""
    import librosa
    import soundfile as sf

    out: dict[int, np.ndarray] = {}
    for pfile, g in df.groupby("parquet"):
        tab = pq.read_table(TORGO / "data" / pfile, columns=["audio"]).column("audio").combine_chunks()
        bytes_col = tab.field("bytes")
        for idx, row in zip(g.index, g["row"]):
            a, sr = sf.read(io.BytesIO(bytes_col[int(row)].as_py()), dtype="float32", always_2d=True)
            a = a.mean(axis=1)
            if sr != SR:
                a = librosa.resample(a, orig_sr=sr, target_sr=SR)
            out[idx] = np.ascontiguousarray(a, dtype=np.float32)
    return [out[i] for i in df.index]


def read_split(spk: str, split: str) -> pd.DataFrame:
    """split in {train, val, test, train5min}. train/val live in <spk>_train.csv."""
    if split in ("train", "val"):
        d = pd.read_csv(SPLITS / f"{spk}_train.csv", keep_default_na=False)
        return d[d["split"] == split].reset_index(drop=True)
    return pd.read_csv(SPLITS / f"{spk}_{split}.csv", keep_default_na=False)


def main() -> None:
    df, stats = clean(load_meta())
    SPLITS.mkdir(parents=True, exist_ok=True)
    cols = ["spk", "gender", "severity", "session", "mic", "parquet", "row", "path", "duration", "transcription", "text_key", "split"]
    report = {"filter": stats, "seed": SEED, "speakers": {}}
    for spk, d in df.groupby("spk"):
        d = split_speaker(d)
        tr = d[d["split"] != "test"]
        te = d[d["split"] == "test"]
        tr[cols].to_csv(SPLITS / f"{spk}_train.csv", index=False)
        te[cols].to_csv(SPLITS / f"{spk}_test.csv", index=False)
        t5 = cap_minutes(d[d["split"] == "train"], 5.0)
        t5[cols].to_csv(SPLITS / f"{spk}_train5min.csv", index=False)
        assert not set(tr["text_key"]) & set(te["text_key"]), "text leakage"
        info = {
            "gender": d["gender"].iloc[0],
            "severity": d["severity"].iloc[0],
            "n_utts": len(d),
            "n_unique_texts": int(d["text_key"].nunique()),
            "minutes": round(d["duration"].sum() / 60, 2),
        }
        for s in ("train", "val", "test"):
            ds = d[d["split"] == s]
            info[f"n_{s}"] = len(ds)
            info[f"{s}_minutes"] = round(ds["duration"].sum() / 60, 2)
            info[f"{s}_texts"] = int(ds["text_key"].nunique())
        info["n_train5min"] = len(t5)
        info["train5min_minutes"] = round(t5["duration"].sum() / 60, 2)
        report["speakers"][spk] = info
    report["chosen"] = CHOSEN
    (SPLITS / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(stats))
    print(pd.DataFrame(report["speakers"]).T.to_string())
    print("chosen:", CHOSEN)


if __name__ == "__main__":
    main()
