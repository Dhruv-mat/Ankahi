"""Fetch tiny public smoke-test clips for ASR (one+ per language), cached under models/smoke/.

en: hf-internal-testing/librispeech_asr_dummy (parquet, ~few MB)
hi/ta: google/fleurs dev split. The tar.gz is streamed and we stop after the
first N members, so only a few MB are transferred (not the 130 MB archive).

    uv run python scripts/asr_smoke_audio.py
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from ankahi.config import MODELS

SMOKE = MODELS / "smoke"
SR = 16000
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{code}/{what}"
FLEURS_CODES = {"hi": "hi_in", "ta": "ta_in"}


def _to_16k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        import librosa

        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def _fetch_en(n: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pandas as pd

    p = hf_hub_download(
        "hf-internal-testing/librispeech_asr_dummy",
        "clean/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(p)
    out = []
    for i, row in df.head(n).iterrows():
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        path = SMOKE / f"en_{i:02d}.wav"
        sf.write(path, _to_16k_mono(wav, sr), SR)
        out.append({"path": str(path), "lang": "en", "reference": row["text"]})
    return out


def _fetch_fleurs(lang: str, n: int) -> list[dict]:
    code = FLEURS_CODES[lang]
    with urllib.request.urlopen(FLEURS.format(code=code, what="dev.tsv")) as r:
        tsv = r.read().decode("utf-8")
    refs = {}
    for row in csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(row) >= 3:
            refs[row[1]] = row[2]  # file name -> raw transcription
    out = []
    with urllib.request.urlopen(FLEURS.format(code=code, what="audio/dev.tar.gz")) as r:
        with tarfile.open(fileobj=r, mode="r|gz") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                name = Path(m.name).name
                wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                wav = _to_16k_mono(wav, sr)
                if len(wav) / SR > 30:
                    continue
                path = SMOKE / f"{lang}_{len(out):02d}.wav"
                sf.write(path, wav, SR)
                out.append({"path": str(path), "lang": lang, "reference": refs.get(name, "")})
                if len(out) >= n:
                    break
    return out


def ensure_smoke(n: int = 2) -> list[dict]:
    """Return [{path, lang, reference}], downloading only what is missing."""
    SMOKE.mkdir(parents=True, exist_ok=True)
    index = SMOKE / "index.json"
    items = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    have = {lang for lang in ("en", "hi", "ta") if sum(i["lang"] == lang for i in items) >= n}
    for lang in ("en", "hi", "ta"):
        if lang in have:
            continue
        items = [i for i in items if i["lang"] != lang]
        items += _fetch_en(n) if lang == "en" else _fetch_fleurs(lang, n)
    index.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return [i for i in items if Path(i["path"]).exists()]


if __name__ == "__main__":
    for item in ensure_smoke():
        print(item["lang"], item["path"], item["reference"][:80])
