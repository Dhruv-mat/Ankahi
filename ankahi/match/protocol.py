"""Cross-condition evaluation protocol + fusion tuning (shared by scripts/match_pilot.py and match_eval.py).

Items: dicts {group, phrase_id, text, cond, feats: Feats}. Per group (language), for every direction
(enrol one condition, query each other one; enrol all-but-one, query the held-out one) a fresh
in-memory bank is built and each query is scored against it. Ranks are pessimistic (ties count
against the query). Fusion parameters are tuned by grid search maximising (top-1, MRR); `cv` holds
out one query condition at a time, tunes on the rest, and evaluates on the held-out condition.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from ankahi.match.bank import PhraseBank
from ankahi.match.fusion import FusionParams, visual_weight, zscore

SCORERS = ("mean", "dtw", "both")
GRID = dict(w_max=[round(0.1 * i, 1) for i in range(11)], slope=[0.0, 4.0, 8.0, 16.0],
            q0=[0.2, 0.35, 0.5, 0.65, 0.8], audio_scorer=list(SCORERS), visual_scorer=list(SCORERS))
QBINS = [0.0, 0.33, 0.66, 1.0001]


def directions(conds: list[str]) -> list[tuple[tuple[str, ...], str]]:
    out = [((a,), b) for a in conds for b in conds if a != b]
    if len(conds) >= 3:
        out += [(tuple(c for c in conds if c != q), q) for q in conds]
    return out


def _z(raw: dict | None) -> dict | None:
    if not raw:
        return None
    zm, zd = zscore(raw["mean"]), zscore(raw["dtw"])
    return {"mean": zm, "dtw": zd, "both": 0.5 * (zm + zd), "raw": raw}


def make_trials(items: list[dict]) -> list[dict]:
    trials = []
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    for g, its in groups.items():
        conds = sorted({it["cond"] for it in its})
        for enrol, qc in directions(conds):
            bank = PhraseBank(root=None, params=FusionParams())
            for it in its:
                if it["cond"] in enrol:
                    bank.add(it["phrase_id"], it["text"], it["feats"], {"cond": it["cond"]})
            ids = list(bank.phrases)
            for it in its:
                if it["cond"] != qc or it["phrase_id"] not in bank.phrases:
                    continue
                _, raw = bank.score(it["feats"])
                trials.append({"group": g, "enrol": "+".join(enrol), "n_enrol": len(enrol), "qcond": qc,
                               "phrase_id": it["phrase_id"], "label": ids.index(it["phrase_id"]), "n": len(ids),
                               "q_a": it["feats"].q_a, "r_v": it["feats"].r_v,
                               "za": _z(raw.get("audio")), "zv": _z(raw.get("visual"))})
    return trials


def _rank(s: np.ndarray, label: int) -> int:
    return int((s >= s[label]).sum() - 1)


def ranks(trials: list[dict], mode: str, p: FusionParams | None = None, ignore_rv: bool = False) -> list[int | None]:
    """mode: audio_mean | audio_dtw | audio_both | visual_mean | visual_dtw | visual_both | fused."""
    out = []
    for t in trials:
        if mode == "fused":
            za, zv = t["za"], t["zv"]
            if za is None and zv is None:
                out.append(None)
                continue
            if zv is None or za is None:
                s = (za or zv)[p.audio_scorer if za else p.visual_scorer]
            else:
                w = visual_weight(t["q_a"], 1.0 if ignore_rv else t["r_v"], p)
                s = (1 - w) * za[p.audio_scorer] + w * zv[p.visual_scorer]
        else:
            mod, sc = mode.split("_")
            z = t["za" if mod == "audio" else "zv"]
            if z is None:
                out.append(None)
                continue
            s = z[sc]
        out.append(_rank(s, t["label"]))
    return out


def acc(rk: list[int | None], idx=None) -> dict:
    r = np.array([x for i, x in enumerate(rk) if x is not None and (idx is None or i in idx)])
    if r.size == 0:
        return {"n": 0}
    return {"n": int(r.size), "top1": round(float((r == 0).mean()), 3), "top3": round(float((r < 3).mean()), 3),
            "mrr": round(float((1.0 / (r + 1)).mean()), 3)}


def breakdown(trials: list[dict], rk: list, keys=("qcond",)) -> dict:
    out = {"all": acc(rk)}
    for key in keys:
        vals = sorted({t[key] for t in trials}, key=str)
        out[key] = {str(v): acc(rk, {i for i, t in enumerate(trials) if t[key] == v}) for v in vals}
    return out


def tune(trials: list[dict], grid: dict = GRID, ignore_rv: bool = False) -> tuple[FusionParams, dict]:
    has_v = any(t["zv"] is not None for t in trials)
    g = dict(grid)
    if not has_v:  # nothing to weight: only the audio scorer matters
        g.update(w_max=[0.0], slope=[0.0], q0=[0.5], visual_scorer=["dtw"])
    best, best_key = None, None
    for vals in itertools.product(*g.values()):
        p = FusionParams(**dict(zip(g.keys(), vals)))
        a = acc(ranks(trials, "fused", p, ignore_rv))
        key = (a.get("top1", 0), a.get("mrr", 0))
        if best_key is None or key > best_key:
            best, best_key = p, key
    return best, {"top1": best_key[0], "mrr": best_key[1]}


def cv(trials: list[dict], key: str = "qcond", ignore_rv: bool = False) -> tuple[list[int | None], dict]:
    """Leave-one-<key>-out: tune on the other values, rank the held-out trials with those params."""
    rk: list[int | None] = [None] * len(trials)
    fold_params = {}
    for v in sorted({t[key] for t in trials}):
        tr = [t for t in trials if t[key] != v]
        te = [i for i, t in enumerate(trials) if t[key] == v]
        p, _ = tune(tr, ignore_rv=ignore_rv)
        fold_params[v] = p.to_dict()
        for i, r in zip(te, ranks([trials[i] for i in te], "fused", p, ignore_rv)):
            rk[i] = r
    return rk, fold_params


def quality_bins(trials: list[dict], rks: dict[str, list]) -> list[dict]:
    out = []
    for lo, hi in zip(QBINS[:-1], QBINS[1:]):
        idx = {i for i, t in enumerate(trials) if lo <= t["q_a"] < hi}
        row = {"q_a_bin": f"[{lo:.2f},{min(hi, 1.0):.2f})", "n": len(idx)}
        for m, rk in rks.items():
            row[m] = acc(rk, idx).get("top1")
        out.append(row)
    return out


MODES = ("audio_mean", "audio_dtw", "audio_both", "visual_mean", "visual_dtw", "visual_both")


def full_report(trials: list[dict]) -> dict:
    """Every single-modality mode + fused (CV), fused (tuned on all = optimistic), fused ignoring r_v (CV)."""
    keys = ("qcond", "group", "n_enrol")
    rks = {m: ranks(trials, m) for m in MODES}
    rep = {m: breakdown(trials, rks[m], keys) for m in MODES}
    rk_cv, folds = cv(trials)
    rks["fused_cv"] = rk_cv
    rep["fused_cv"] = breakdown(trials, rk_cv, keys)
    rep["fused_cv"]["fold_params"] = folds
    p_all, _ = tune(trials)
    rks["fused_all"] = ranks(trials, "fused", p_all)
    rep["fused_tuned_on_all"] = breakdown(trials, rks["fused_all"], keys)
    rk_norv, folds_norv = cv(trials, ignore_rv=True)
    rep["fused_cv_ignore_rv"] = breakdown(trials, rk_norv, keys)
    rep["fused_cv_ignore_rv"]["fold_params"] = folds_norv
    w = [visual_weight(t["q_a"], t["r_v"], p_all) for t in trials]
    return {"params_tuned_on_all": p_all.to_dict(), "report": rep,
            "visual_weight_used": {"mean": round(float(np.mean(w)), 3), "max": round(float(np.max(w)), 3)},
            "quality_bins_top1": quality_bins(trials, {k: rks[k] for k in ("audio_dtw", "visual_dtw", "fused_cv")}),
            "n_trials": len(trials)}
