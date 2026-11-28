"""Sanity checks for the SYNTHETIC dataset (data/synthetic/manifest.csv).

Run (main venv): py -3.11 -m uv run python scripts/synth_dataset_check.py
Checks: every path exists; 16 kHz mono PCM_16; duration range and <=30 s; silence (RMS) and
clipping; severity balance per language x condition; split leakage; synthetic=yes everywhere;
split shares. Exits 1 on any error.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_common import SYN  # noqa: E402


def main() -> int:
    m = pd.read_csv(SYN / "manifest.csv", keep_default_na=False)
    errors, warns = [], []
    print(f"rows={len(m)}")
    print("counts lang x condition x severity:")
    print(m.groupby(["lang", "condition", "severity"]).size().unstack(fill_value=0).to_string())
    if (m["synthetic"] != "yes").any():
        errors.append("synthetic != yes on some rows")
    stats = defaultdict(list)
    n_silent = n_clip = 0
    for r in m.itertuples():
        p = SYN / r.path
        if not p.exists():
            errors.append(f"missing {r.path}")
            continue
        info = sf.info(p)
        if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
            errors.append(f"format {r.path}: {info.samplerate} {info.channels} {info.subtype}")
        if info.duration > 30:
            errors.append(f"too long {r.path} {info.duration:.1f}s")
        x, _ = sf.read(p, dtype="float32")
        rms_db = 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)
        peak = float(np.max(np.abs(x)))
        stats[(r.lang, r.condition)].append((info.duration, rms_db, peak))
        if rms_db < -60 or peak < 0.003:
            n_silent += 1
            errors.append(f"silent {r.path} rms={rms_db:.1f} dB")
        if peak >= 0.999 or np.mean(np.abs(x) >= 0.999) > 1e-4:
            n_clip += 1
            errors.append(f"clipping {r.path} peak={peak:.4f}")
    print("\nlang cond: n, dur min/mean/max (s), rms mean (dBFS), peak max")
    for (lg, c), v in sorted(stats.items()):
        a = np.array(v)
        print(f"{lg} {c:8s}: n={len(a)} dur {a[:,0].min():.1f}/{a[:,0].mean():.1f}/{a[:,0].max():.1f} "
              f"rms {a[:,1].mean():.1f} peak<= {a[:,2].max():.3f}")
    for (lg, c), g in m[m.condition != "clean"].groupby(["lang", "condition"]):
        cnt = g.severity.value_counts()
        if cnt.max() - cnt.min() > 1:
            warns.append(f"severity imbalance {lg}/{c}: {cnt.to_dict()}")
    sp = m.groupby("sentence_id").split.nunique()
    if (sp > 1).any():
        errors.append(f"split leakage: {list(sp[sp > 1].index[:5])}")
    shares = (m[m.condition == "clean"].groupby("lang").split.value_counts(normalize=True)
              .unstack(fill_value=0).round(3))
    print("\nsplit share (sentences):")
    print(shares.to_string())
    print(f"\nsilent={n_silent} clipped={n_clip}")
    for w in warns:
        print("WARN", w)
    for e in errors[:30]:
        print("ERROR", e)
    print(f"errors={len(errors)} warnings={len(warns)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
