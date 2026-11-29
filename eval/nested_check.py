"""Item 3 (30 Nov overnight): honest check of the v2 settings, which were chosen on the same 5-fold CV that reported them.

    py -3.11 -m uv run python eval/nested_check.py

Nested selection over the fixed candidate set of the overnight sweep, using the cached out-of-fold predictions
(data/cv/<config>/*.json; no retraining): for each outer fold k, every candidate config is scored on the OTHER four
folds' out-of-fold takes, the best (top-1 WER strict) is selected, and only its predictions on fold k are kept. Pooled
over k this estimates "run the sweep, ship the winner" without the selection having seen the reported fold.
Two versions: (a) selected single-seed config; (b) the same, but when the selected config is the eventual v2 winner its
3-seed average is used (only the winner was averaged). Compared with the naive CV number (selection on all folds) and
with v1, paired sentence bootstrap 10k. Caveat: inner folds' predictions come from models whose training data included
fold k (standard CV reuse); the selection never looks at fold k's errors.
Writes logs/nested_check.json and docs/honest-check.md (the held-out and TORGO sections are appended by hand).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval.cv_personal as cv  # noqa: E402

CV = ROOT / "data" / "cv"
M = "wer_strict"
CANDS = {
    "hi": {"v1": "v1/hi_vaani_personal", "xl": "sw_sweep_xl/cand", "aug": "sw_sweep_aug/cand", "lr_half": "sw_sweep_lr_half/cand",
           "lr_x2": "sw_sweep_lr_x2/cand", "fresh_r8": "sw_sweep_fresh_r8/cand", "fresh_r16": "sw_sweep_fresh_r16/cand",
           "fresh_r32": "sw_sweep_fresh_r32/cand", "fresh_r32_L6": "sw_sweep_fresh_r32_L6/cand", "fresh_r32_L24": "sw_sweep_fresh_r32_L24/cand"},
    "en": {"v1": "v1/en_personal", "aug": "sw_sweep_en_aug/cand", "r8": "sw_sweep_en_r8/cand", "r32": "sw_sweep_en_r32/cand",
           "lr_half": "sw_sweep_en_lr_half/cand", "lr_x2": "sw_sweep_en_lr_x2/cand", "L8": "sw_sweep_en_L8/cand", "L32": "sw_sweep_en_L32/cand"},
}
WINNER = {"hi": ("lr_x2", "sw_seeds_hi_avg3/cand"), "en": ("aug", "sw_seeds_en_en_avg3/cand")}


def load(rel: str, paths: list[str]) -> list[dict]:
    d = json.loads((CV / f"{rel}.json").read_text(encoding="utf-8"))
    missing = [p for p in paths if p not in d or "best3" not in d[p]]
    if missing:
        raise KeyError(f"{rel}: {len(missing)} takes missing")
    return [d[p] for p in paths]


def rate(recs: list[dict], idx, kind="top1") -> float:
    e = sum(recs[i][kind][M] * recs[i]["lens"][M] for i in idx)
    n = sum(recs[i]["lens"][M] for i in idx)
    return e / max(n, 1)


def run_lang(lang: str, takes, folds) -> dict:
    t = takes[takes["lang"] == lang].reset_index(drop=True)
    paths = list(t["path"])
    fold = np.array([folds["langs"][lang][s] for s in t["sentence_id"]])
    sids = list(t["sentence_id"])
    recs = {c: load(rel, paths) for c, rel in CANDS[lang].items()}
    win_cfg, win_rel = WINNER[lang]
    win_avg = load(win_rel, paths)
    chosen, nested_a, nested_b = {}, [None] * len(paths), [None] * len(paths)
    for k in range(5):
        inner = [i for i in range(len(paths)) if fold[i] != k]
        outer = [i for i in range(len(paths)) if fold[i] == k]
        best = min(recs, key=lambda c: (rate(recs[c], inner), rate(recs[c], inner, "best3")))
        chosen[k] = best
        for i in outer:
            nested_a[i] = recs[best][i]
            nested_b[i] = win_avg[i] if best == win_cfg else recs[best][i]
    naive_best = min(recs, key=lambda c: (rate(recs[c], range(len(paths))), rate(recs[c], range(len(paths)), "best3")))
    rows = {"v1": recs["v1"], "naive_cv_winner_single": recs[naive_best], "naive_cv_v2_avg3": win_avg,
            "nested_single": nested_a, "nested_with_avg": nested_b}
    summ = cv.summarize_rows({n: (r, sids) for n, r in rows.items()},
                             [(n, "v1") for n in rows if n != "v1"])
    out = {"n_takes": len(paths), "chosen_per_outer_fold": chosen, "naive_winner": naive_best, "rows": {}, "vs_v1": {}}
    for n, r in summ["rows"].items():
        out["rows"][n] = {k: r[k][M] for k in ("top1", "best3")}
    for p, r in summ["paired"].items():
        out["vs_v1"][p.split(" - ")[0]] = {k: {"delta": r[k]["delta"][M], "ci95": r[k]["ci95"][M]} for k in ("top1", "best3")}
    return out


def main() -> None:
    takes = cv.load_takes()
    folds = json.loads((ROOT / "eval" / "cv_folds.json").read_text(encoding="utf-8"))
    res = {lang: run_lang(lang, takes, folds) for lang in ("hi", "en")}
    (ROOT / "logs" / "nested_check.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    L = ["# Honest check: how optimistic are the v2 numbers?", "",
         "The v2 recipe was chosen on the same 5-fold CV that reported it. `eval/nested_check.py` re-runs the selection "
         "**nested**: for each outer fold, the sweep's candidate configs are compared on the other four folds only, and the "
         "winner is scored on the held-out fold. Same cached predictions, no retraining. WER strict, pooled; Δ vs v1 with "
         "paired sentence-bootstrap 95 % CI.", "",
         "| lang | estimate | top-1 WER | best-of-3 WER | Δ top-1 vs v1 [95 % CI] |", "|---|---|---|---|---|"]
    names = {"v1": "v1 (live before)", "naive_cv_winner_single": "naive CV, best single config", "naive_cv_v2_avg3": "naive CV, v2 (3-seed average) = headline",
             "nested_single": "**nested**, selected single config", "nested_with_avg": "**nested**, selected config (+avg when it is the winner)"}
    for lang, r in res.items():
        for n, lab in names.items():
            v = r["vs_v1"].get(n)
            d = f"{100 * v['top1']['delta']:+.1f} [{100 * v['top1']['ci95'][0]:+.1f}, {100 * v['top1']['ci95'][1]:+.1f}]" if v else "-"
            L.append(f"| {lang} | {lab} | {100 * r['rows'][n]['top1']:.1f} % | {100 * r['rows'][n]['best3']:.1f} % | {d} |")
        L.append(f"| {lang} | (configs chosen per outer fold) | {', '.join(r['chosen_per_outer_fold'][k] for k in range(5))} | | |")
    (ROOT / "docs" / "honest-check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
