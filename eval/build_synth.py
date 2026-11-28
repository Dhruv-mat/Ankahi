"""Build the SYNTHETIC degraded-speech eval set from Google FLEURS (CC-BY-4.0).

    py -3.11 -m uv run python -m eval.build_synth

1. Streams FLEURS test split (hi_in, en_us, ta_in); takes the first 25 utterances
   per language (stream order) with 3-12 s duration, skipping repeated FLEURS
   sentence ids so each clip is a distinct sentence. Saves 16 kHz mono to
   data/synth/clean/.
2. Applies eval.degrade conditions -> data/synth/<condition>/.
3. Writes eval/synth_manifest.csv, logs/synth_levels.csv (RMS/peak per clip) and
   eval/synth_attribution.csv (FLEURS ids).
Idempotent: existing clean clips are reused (no re-download if all present).
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.degrade import CONDITIONS, SR, apply

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "data" / "synth"
MANIFEST = ROOT / "eval" / "synth_manifest.csv"
ATTRIB = ROOT / "eval" / "synth_attribution.csv"
SOURCES = SYNTH / "sources.json"
LEVELS = ROOT / "logs" / "synth_levels.csv"
CONFIGS = {"hi": "hi_in", "en": "en_us", "ta": "ta_in"}
N_PER_LANG = 25
MIN_S, MAX_S = 3.0, 12.0


def _load_wav(audio: dict) -> np.ndarray:
    import librosa

    x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


def fetch_clean() -> list[dict]:
    if SOURCES.exists():
        rows = json.loads(SOURCES.read_text(encoding="utf-8"))
        if len(rows) == N_PER_LANG * len(CONFIGS) and all((ROOT / r["clean_path"]).exists() for r in rows):
            print(f"reusing {len(rows)} clean clips")
            return rows
    from datasets import Audio, load_dataset

    (SYNTH / "clean").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for lang, cfg in CONFIGS.items():
        ds = load_dataset("google/fleurs", cfg, split="test", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        seen: set[int] = set()
        k = 0
        for stream_idx, ex in enumerate(ds):
            if ex["id"] in seen:
                continue
            x = _load_wav(ex["audio"])
            dur = x.size / SR
            if not (MIN_S <= dur <= MAX_S):
                continue
            seen.add(ex["id"])
            name = f"{lang}_{k:02d}_fleurs{ex['id']}"
            rel = Path("data/synth/clean") / f"{name}.wav"
            sf.write(ROOT / rel, x, SR, subtype="PCM_16")
            ref = ex["raw_transcription"] if lang == "en" else ex["transcription"]
            rows.append({
                "clip_id": name, "lang": lang, "fleurs_config": cfg, "fleurs_id": ex["id"],
                "fleurs_file": ex["audio"].get("path"), "stream_index": stream_idx,
                "gender": ex.get("gender"), "duration_s": round(dur, 3),
                "reference": ref, "clean_path": rel.as_posix(),
            })
            k += 1
            if k >= N_PER_LANG:
                break
        print(f"{lang}: {k} clips")
        if k < N_PER_LANG:
            sys.exit(f"only {k} clips found for {lang}")
    SOURCES.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def main() -> None:
    rows = fetch_clean()
    for c in CONDITIONS:
        (SYNTH / c).mkdir(parents=True, exist_ok=True)
    LEVELS.parent.mkdir(exist_ok=True)
    manifest, levels = [], []
    for r in rows:
        x, sr = sf.read(ROOT / r["clean_path"], dtype="float32")
        assert sr == SR
        for c in CONDITIONS:
            rel = Path("data/synth") / c / f"{r['clip_id']}.wav"
            if c == "clean":
                y = x
            elif (ROOT / rel).exists():
                y, _ = sf.read(ROOT / rel, dtype="float32")
            else:
                y = apply(x, c, r["clip_id"])
                sf.write(ROOT / rel, y, SR, subtype="PCM_16")
            dur = y.size / SR
            assert dur <= 30.0, (rel, dur)
            rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
            peak = float(np.max(np.abs(y)))
            # silent = essentially no signal; quiet_source = very low-level FLEURS
            # source (Whisper's log-mel is level-normalised, so kept as-is)
            flag = "silent" if peak < 1e-3 else ("quiet_source" if rms < 1e-3 else ("clipping" if peak >= 0.999 else ""))
            levels.append({"path": rel.as_posix(), "condition": c, "duration_s": round(dur, 3),
                           "rms": round(rms, 5), "rms_dbfs": round(float(20 * np.log10(rms + 1e-12)), 2),
                           "peak": round(peak, 4), "flag": flag})
            manifest.append({"path": rel.as_posix(), "lang": r["lang"], "speaker": f"fleurs{r['fleurs_id']}",
                             "condition": c, "simulated": "synthetic", "reference": r["reference"]})
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    with LEVELS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(levels[0]))
        w.writeheader()
        w.writerows(levels)
    with ATTRIB.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "lang", "fleurs_config", "fleurs_split", "fleurs_id", "fleurs_file", "license"])
        for r in rows:
            w.writerow([r["clip_id"], r["lang"], r["fleurs_config"], "test", r["fleurs_id"], r["fleurs_file"],
                        "CC-BY-4.0, Google FLEURS (Conneau et al. 2022)"])
    flagged = [l for l in levels if l["flag"]]
    print(f"manifest: {len(manifest)} rows; flagged levels: {len(flagged)}")
    for l in flagged:
        print("  ", l)


if __name__ == "__main__":
    main()
