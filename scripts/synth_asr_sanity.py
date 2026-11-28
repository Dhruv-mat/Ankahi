"""ASR sanity spot-check on the SYNTHETIC dataset (NOT a headline metric).

Top-1 CER of ankahi.asr.transcribe on N clean and N severe clips per language
(severe clips spread over the three conditions), to confirm that clean TTS is
intelligible and that severe damage is meaningful.  Writes logs/synth_asr_sanity.json.

Run (main venv): py -3.11 -m uv run python scripts/synth_asr_sanity.py [--n 10]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_common import SYN  # noqa: E402


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--langs", nargs="*", default=["hi", "en", "ta"])
    args = ap.parse_args()
    from ankahi.asr import transcribe

    m = pd.read_csv(SYN / "manifest.csv", keep_default_na=False)
    out: dict = {"note": "SYNTHETIC sanity check only, not a headline metric", "n_per_group": args.n}
    for lang in args.langs:
        g = m[m.lang == lang]
        groups = {"clean": g[g.condition == "clean"].sample(args.n, random_state=0)}
        sev = g[g.severity == "severe"]
        per = [sev[sev.condition == c].sample(min(len(sev[sev.condition == c]), 4), random_state=0)
               for c in ("whisper", "slurred", "noisy")]
        groups["severe"] = pd.concat(per).sample(frac=1, random_state=0).head(args.n)
        res = {}
        for name, df in groups.items():
            refs, hyps, rows = [], [], []
            for r in df.itertuples():
                x, sr = sf.read(SYN / r.path, dtype="float32")
                assert sr == 16000
                hyp = transcribe(np.ascontiguousarray(x), lang, n_best=1).hypotheses[0].text
                refs.append(norm(r.reference))
                hyps.append(norm(hyp))
                rows.append({"path": r.path, "condition": r.condition, "ref": r.reference, "hyp": hyp})
            cer = jiwer.cer(refs, hyps)
            wer = jiwer.wer(refs, hyps)
            res[name] = {"n": len(refs), "cer": round(cer, 4), "wer": round(wer, 4), "rows": rows}
            print(f"{lang} {name}: n={len(refs)} CER={cer:.3f} WER={wer:.3f}", flush=True)
        out[lang] = res
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "synth_asr_sanity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
