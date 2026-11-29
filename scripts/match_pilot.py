"""Phrase-matching pilot on the user's existing 60 clips (eval/manifest.csv; whisper/slurred are SIMULATED).

    PYTHONIOENCODING=utf-8 py -3.11 -m uv run python scripts/match_pilot.py [--layers 3 6 9 12]

Per language: enrol one condition, query each other one (6 directions) and enrol two, query the
third (3). Reports audio (mean-pool vs DTW), visual (existing Auto-AVSR feats in data/visual_feats/),
fused (leave-one-query-condition-out CV), a WavLM layer sweep, and match latency on a 30-phrase bank.
WavLM features are cached in data/match_cache/pilot/ (gitignored). Output: logs/match_pilot.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi.match import features as F  # noqa: E402
from ankahi.match import protocol as P  # noqa: E402
from ankahi.match.bank import PhraseBank  # noqa: E402

CACHE = ROOT / "data/match_cache/pilot"


def asr_scores() -> dict:
    p = ROOT / "logs/real_nbest.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["path"].replace("\\", "/")] = float(r["hypotheses"][0][1])
    return out


def load_items(layers: list[int]) -> tuple[list[dict], dict]:
    rows = list(csv.DictReader(open(ROOT / "eval/manifest.csv", encoding="utf-8")))
    vindex = json.loads((ROOT / "data/visual_feats/index.json").read_text(encoding="utf-8"))
    lp = asr_scores()
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = []
    t_ext = []
    for r in rows:
        lang, cond, num = r["lang"], r["condition"], Path(r["path"]).stem
        audio = F.load_audio(ROOT / r["path"])
        seg, span = F.trim(audio)
        cp = CACHE / f"{lang}_{cond}_{num}.npz"
        z = np.load(cp) if cp.exists() else None
        if z is None or any(f"l{l}" not in z.files for l in layers):
            t0 = time.perf_counter()
            L = F.wavlm_layers(seg, sorted(set(layers)))
            t_ext.append((time.perf_counter() - t0) * 1000)
            np.savez(cp, **{f"l{l}": v.astype(np.float16) for l, v in L.items()})
        else:
            L = {l: z[f"l{l}"].astype(np.float32) for l in layers}
        key = f"{lang}/{cond}/{num}"
        vp = ROOT / f"data/visual_feats/{lang}/{cond}/{num}.npy"
        v = np.load(vp) if vp.exists() else None
        raw.append(dict(group=lang, phrase_id=f"{lang}_{num}", text=r["reference"], cond=cond, audio=audio, layers=L,
                        v=v, r_v=F.visual_reliability(vindex.get(key)), lp=lp.get(r["path"]), seg_s=len(seg) / F.SR))
    info = {"wavlm_extract_ms_per_clip_cpu": round(float(np.median(t_ext)), 1) if t_ext else "cached",
            "speech_s_median": round(float(np.median([x["seg_s"] for x in raw])), 2),
            "asr_logprob_available": sum(x["lp"] is not None for x in raw)}
    return raw, info


def items_for(raw: list[dict], layer: int, use_asr: bool = True) -> list[dict]:
    out = []
    for x in raw:
        f = F.build(x["audio"], F.SR, v_frames=x["v"], r_v=x["r_v"], layer=layer,
                    asr_logprob=x["lp"] if use_asr else None, audio_layers=x["layers"])
        out.append({k: x[k] for k in ("group", "phrase_id", "text", "cond")} | {"feats": f})
    return out


def latency(items: list[dict], n_phrases: int = 30, reps: int = 20) -> dict:
    """30-phrase bank (2 examples each, built from the pilot clips), time match_feats per query."""
    bank = PhraseBank(root=None)
    by_pid = {}
    for it in items:
        by_pid.setdefault(it["phrase_id"], []).append(it)
    pids = list(by_pid)[:n_phrases]
    for i in range(n_phrases):
        for it in by_pid[pids[i % len(pids)]][:2]:
            bank.add(f"p{i}", it["text"], it["feats"])
    qs = [it["feats"] for it in items[:reps]]
    ts = []
    for q in qs:
        t0 = time.perf_counter()
        bank.match_feats(q, k=3)
        ts.append((time.perf_counter() - t0) * 1000)
    return {"bank_phrases": n_phrases, "bank_examples": len(bank.examples), "queries": len(ts),
            "match_ms_median": round(float(np.median(ts)), 1), "match_ms_p95": round(float(np.percentile(ts, 95)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 6, 9, 12])
    ap.add_argument("--layer", type=int, default=F.LAYER, help="layer used for the main report")
    a = ap.parse_args()
    layers = sorted(set(a.layers) | {a.layer})
    raw, info = load_items(layers)

    sweep = {}
    for l in layers:
        tr = P.make_trials(items_for(raw, l))
        sweep[l] = {m: P.acc(P.ranks(tr, m)) for m in ("audio_mean", "audio_dtw", "audio_both")}
        print(f"layer {l}: " + "  ".join(f"{m} {v['top1']:.2f}/{v['top3']:.2f}" for m, v in sweep[l].items()))

    items = items_for(raw, a.layer)
    trials = P.make_trials(items)
    rep = P.full_report(trials)
    # audio-quality estimate without ASR scores (what match() sees when no ASR result is passed)
    tr_noasr = P.make_trials(items_for(raw, a.layer, use_asr=False))
    rk, folds = P.cv(tr_noasr)
    rep["report"]["fused_cv_no_asr_quality"] = P.breakdown(tr_noasr, rk) | {"fold_params": folds}

    qa = {c: round(float(np.mean([it["feats"].q_a for it in items if it["cond"] == c])), 3)
          for c in ("normal", "whisper", "slurred")}
    rv = {f"{g}/{c}": round(float(np.mean([it["feats"].r_v for it in items if it["cond"] == c and it["group"] == g])), 3)
          for g in ("en", "hi") for c in ("normal", "whisper", "slurred")}
    out = {"data": "eval/manifest.csv: 60 clips, 1 speaker (dhruv), 10 sentences x {normal, whisper*, slurred*} x {hi, en};"
                   " * = SIMULATED by the user", "chance": {"top1": 0.1, "top3": 0.3},
           "model": F.WAVLM_ID, "layer": a.layer, "layer_sweep": sweep, "features": info,
           "mean_q_a_by_cond": qa, "mean_r_v_by_lang_cond": rv, **rep, "latency": latency(items)}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/match_pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    R = rep["report"]
    for m in ("audio_mean", "audio_dtw", "visual_mean", "visual_dtw", "fused_cv", "fused_tuned_on_all"):
        per = "  ".join(f"{c} {v['top1']:.2f}/{v['top3']:.2f}" for c, v in R[m]["qcond"].items())
        print(f"{m:20s} all {R[m]['all']['top1']:.2f}/{R[m]['all']['top3']:.2f}   {per}")
    print("params (all):", rep["params_tuned_on_all"], "| w_v used:", rep["visual_weight_used"])
    print("q_a by cond:", qa, "| latency:", out["latency"], "| features:", info)


if __name__ == "__main__":
    main()
