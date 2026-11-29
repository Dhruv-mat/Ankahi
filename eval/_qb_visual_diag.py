"""Diagnostic: is chance-level visual matching a bug or a property of the features? (eval-only, derived numbers)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ankahi.match.dtw import l2norm, sym_dtw
ids = [f"pb{i:02d}" for i in range(1, 23)]
V = {(p, t): np.load(ROOT / f"data/visual_feats/phrasebank/{p}/take{t}.npy").astype(np.float32) for p in ids for t in (1, 2)}
def acc(fn):
    r1 = r3 = n = 0
    for q, t in ((1, 2), (2, 1)):
        for i, p in enumerate(ids):
            s = np.array([fn(V[(p, q)], V[(o, t)]) for o in ids])
            rk = int((s >= s[i]).sum() - 1); n += 1; r1 += rk == 0; r3 += rk < 3
    return round(r1 / n, 3), round(r3 / n, 3)
mp = lambda a, b: float(l2norm(a.mean(0)) @ l2norm(b.mean(0)))
def mpc(a, b): return float(l2norm(a.mean(0) - a.mean()) @ l2norm(b.mean(0) - b.mean()))
def dtw(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return float(sym_dtw(a, [b])[0])
out = {"mean_cos_raw": acc(mp), "dtw_cmn_untrimmed": acc(dtw),
       "frames": [int(np.mean([v.shape[0] for v in V.values()])), int(min(v.shape[0] for v in V.values()))],
       "feat_std_over_time_mean": round(float(np.mean([v.std(0).mean() for v in V.values()])), 4),
       "same_phrase_vs_other_cos_mean": [round(float(np.mean([mp(V[(p, 1)], V[(p, 2)]) for p in ids])), 4),
                                         round(float(np.mean([mp(V[(p, 1)], V[(o, 2)]) for p in ids for o in ids if o != p])), 4)]}
print(json.dumps(out)); (ROOT / "logs/quality_bar_visual_diag.json").write_text(json.dumps(out), encoding="utf-8")
