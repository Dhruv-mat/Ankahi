"""Hindi-only corrector comparison: Gemma (local) vs Sarvam-105B, v2 vs Hinglish prompt (v2h).

Data (the user's real Hindi takes; transcripts stay in data/cv/, never in logs/hindi_corrector_cmp.json):
  personal: 35 Personalise hi takes, out-of-fold n-best from the v1 hi_vaani_personal fold adapters (guarded decoder)
  eval:     30 hi eval clips (logs/real_nbest_wc.jsonl; base IndicWhisper n-best)
Stages: decode (GPU, ASR) -> correct (LLM calls, cached) -> report.   NOTE: backend 'sarvam' sends transcript TEXT to Sarvam.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("ANKAHI_CLOUD_RETRY", "0")
os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = ROOT / "data" / "cv" / "hindi_corrector"
NBEST = OUT / "personal_nbest.json"
NBEST_BIAS = OUT / "personal_nbest_bias.json"
CORR = OUT / "corrections.json"
REPORT = ROOT / "logs" / "hindi_corrector_cmp.json"
CONFIGS = {  # name -> (backend, prompt version)
    "gemma_v2": ("ollama", "v2"), "gemma_v2h": ("ollama", "v2h"),
    "sarvam_v2": ("sarvam", "v2"), "sarvam_v2h": ("sarvam", "v2h"),
}
B = 10000


def _asr_dict(res) -> dict:
    return res.model_dump() if hasattr(res, "model_dump") else res.dict()


def load_personal():
    from eval import cv_personal as cv

    t = cv.load_takes()
    folds = cv.ensure_folds(t)
    t = t[t["lang"] == "hi"].copy()
    t["fold"] = [folds["langs"]["hi"][s] for s in t["sentence_id"]]
    return t.reset_index(drop=True)


def decode(args):
    from ankahi.asr import adapters, guard, models, transcribe
    from eval import cv_personal as cv

    t = load_personal()
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {"nobias": (NBEST, None)}
    if args.bias_ab:
        variants["vocab"] = (NBEST_BIAS, "vocab")
        variants["vocab+phrases"] = (OUT / "personal_nbest_bias_phr.json", "phr")
    old = adapters.ADAPTER_DIR
    adapters.ADAPTER_DIR = cv.CV_ADAPTERS / "v1" / "hi_vaani_personal"
    try:
        for name, (path, mode) in variants.items():
            cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            guard.HI_PHRASE_BIAS = mode == "phr"
            for r in t.itertuples():
                if r.path in cache:
                    continue
                kw = {"vocab": ["Dhruv"]} if mode else {}  # personal vocab is Roman on purpose: exercises the transliteration
                res = transcribe(cv.load_audio(r.path), "hi", user_id=f"fold{int(r.fold)}", n_best=5, model="indicwhisper-hi", **kw)
                cache[r.path] = _asr_dict(res)
            path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(name, len(cache), flush=True)
    finally:
        adapters.ADAPTER_DIR = old
        models.unload()


def clips():
    """[(id, set, reference, ASRResult)]"""
    from ankahi.types import ASRResult

    t = load_personal()
    nb = json.loads(NBEST.read_text(encoding="utf-8"))
    out = [(r.path, "personal", r.reference, ASRResult(**nb[r.path])) for r in t.itertuples()]
    for l in open(ROOT / "logs" / "real_nbest_wc.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["lang"] == "hi":
            out.append((d["path"], "eval_" + d["condition"], d["reference"], ASRResult(**d["asr"])))
    return out


def correct_stage(args):
    from ankahi.correct import correct, warmup

    cs = clips()
    cache = json.loads(CORR.read_text(encoding="utf-8")) if CORR.exists() else {}
    warmup("ollama")
    for name in args.configs:
        backend, ver = CONFIGS[name]
        c = cache.setdefault(name, {})
        n = 0
        for cid, _s, _ref, asr in cs:
            if cid in c and c[cid]["mode"] != "fallback_top1":
                continue
            t0 = time.perf_counter()
            for attempt in range(4):  # Sarvam rate limit (HTTP 429) shows up as fallback_top1: wait and retry, never cache it
                r = correct(asr, [], [], backend=backend, prompt_version=ver, skip=False)
                if r.mode != "fallback_top1" or backend != "sarvam":
                    break
                time.sleep(4 * (attempt + 1))
            if backend == "sarvam":
                time.sleep(1.0)
            c[cid] = {"sentence": r.sentence, "mode": r.mode, "backend": r.backend, "conf": r.confidence,
                      "needs_confirm": r.needs_confirm, "source_rank": r.source_rank,
                      "ms": round((time.perf_counter() - t0) * 1000, 1)}
            n += 1
        CORR.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(name, "new calls", n, flush=True)


def errs(ref, hyp):
    from ankahi.asr.metrics import score_all
    from eval.cv_personal import _lens

    sc, ln = score_all(ref, hyp, "hi"), _lens(ref, "hi")
    return {m: sc[m] * ln[m] for m in ("wer_strict", "wer_translit", "cer_strict", "cer_translit")}, ln


def report(args):
    from ankahi.correct import should_skip

    cs = clips()
    cache = json.loads(CORR.read_text(encoding="utf-8"))
    M = ("wer_strict", "wer_translit", "cer_strict", "cer_translit")
    rows = {}  # variant -> metric -> array of errors per clip
    L = {m: [] for m in M}
    for cid, _s, ref, asr in cs:
        e1, ln = errs(ref, asr.hypotheses[0].text)
        for m in M:
            L[m].append(ln[m])
    L = {m: np.array(v, float) for m, v in L.items()}
    names = ["top1", "best5"] + list(CONFIGS)
    E = {n: {m: [] for m in M} for n in names}
    skip = np.array([should_skip(a) for _, _, _, a in cs])
    for cid, _s, ref, asr in cs:
        per = [errs(ref, h.text)[0] for h in asr.hypotheses]
        for m in M:
            E["top1"][m].append(per[0][m])
            E["best5"][m].append(min(p[m] for p in per))
        for n in CONFIGS:
            E[n][m := "x"] = E[n].get("x", [])  # placeholder removed below
            e, _ = errs(ref, cache[n][cid]["sentence"])
            for m in M:
                E[n][m].append(e[m])
    for n in names:
        E[n].pop("x", None)
        E[n] = {m: np.array(v, float) for m, v in E[n].items()}
    sets = np.array([s for _, s, _, _ in cs])
    masks = {"all": np.ones(len(cs), bool), "personal": sets == "personal", "eval": np.char.startswith(sets.astype(str), "eval")}
    for c in ("normal", "whisper", "slurred"):
        masks["eval_" + c] = sets == "eval_" + c
    rate = lambda n, m, k: float(E[n][m][k].sum() / L[m][k].sum()) if k.sum() else None  # noqa: E731
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n": {k: int(v.sum()) for k, v in masks.items()},
           "sets": "personal = 35 Personalise hi takes (out-of-fold v1 hi_vaani_personal n-best); eval = 30 hi eval clips (base IndicWhisper). Acted/simulated speech.",
           "llm_called_on_every_clip": True, "pooled_rates": {}, "gap_closed": {}, "improved_worsened": {}, "latency_ms": {}, "fallbacks": {}}
    for k, mask in masks.items():
        out["pooled_rates"][k] = {n: {m: rate(n, m, mask) for m in M} for n in names}
    for k in ("all", "personal", "eval"):
        mask = masks[k]
        for m in ("wer_strict", "wer_translit"):
            t1, b5 = rate("top1", m, mask), rate("best5", m, mask)
            out["gap_closed"].setdefault(k, {})[m] = {n: (t1 - rate(n, m, mask)) / (t1 - b5) if t1 > b5 else None for n in CONFIGS}
    for n in CONFIGS:
        d = E[n]["wer_strict"] - E["top1"]["wer_strict"]
        dt = E[n]["wer_translit"] - E["top1"]["wer_translit"]
        out["improved_worsened"][n] = {"strict": {"improved": int((d < 0).sum()), "worsened": int((d > 0).sum()), "same": int((d == 0).sum())},
                                       "translit": {"improved": int((dt < 0).sum()), "worsened": int((dt > 0).sum()), "same": int((dt == 0).sum())}}
        ms = [cache[n][cid]["ms"] for cid, *_ in cs]
        out["latency_ms"][n] = {"mean": round(statistics.mean(ms)), "p50": round(statistics.median(ms)), "p90": round(float(np.percentile(ms, 90)))}
        out["fallbacks"][n] = {"fallback_top1": sum(cache[n][cid]["mode"] == "fallback_top1" for cid, *_ in cs),
                               "picked_non_top1": sum(cache[n][cid]["source_rank"] not in (0, None) for cid, *_ in cs),
                               "edits": sum(cache[n][cid]["mode"] == "edit" for cid, *_ in cs)}
    # production behaviour: skip the LLM when the n-best agree (should_skip), else the LLM output
    out["production_skip"] = {"skip_share": float(skip.mean()), "pooled_rates_all": {}}
    for n in CONFIGS:
        r = {}
        for m in ("wer_strict", "wer_translit"):
            e = np.where(skip, E["top1"][m], E[n][m])
            r[m] = float(e.sum() / L[m].sum())
        out["production_skip"]["pooled_rates_all"][n] = r
    # paired bootstrap (clips resampled) for the two best configs on strict + translit WER, plus each vs top-1
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cs), size=(B, len(cs)))
    def boot(a, b, m):
        da = (E[a][m][idx].sum(1) / L[m][idx].sum(1)) - (E[b][m][idx].sum(1) / L[m][idx].sum(1))
        pt = E[a][m].sum() / L[m].sum() - E[b][m].sum() / L[m].sum()
        return {"delta": float(pt), "ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]}
    rank = sorted(CONFIGS, key=lambda n: E[n]["wer_strict"].sum() + E[n]["wer_translit"].sum())
    best2 = rank[:2]
    out["best_two"] = best2
    out["paired_bootstrap"] = {"resample": "clips (n=%d), %d resamples, delta = first minus second (negative = first better)" % (len(cs), B)}
    for a, b in [(best2[0], best2[1])] + [(n, "top1") for n in CONFIGS] + [("gemma_v2h", "gemma_v2"), ("sarvam_v2h", "sarvam_v2"), ("sarvam_v2", "gemma_v2"), ("sarvam_v2h", "gemma_v2h")]:
        out["paired_bootstrap"][f"{a} - {b}"] = {m: boot(a, b, m) for m in ("wer_strict", "wer_translit")}
    # biasing A/B (top-1 pooled over the 35 personal takes)
    ab = {}
    from ankahi.types import ASRResult
    t = load_personal()
    for nm, p in (("nobias", NBEST), ("vocab", NBEST_BIAS), ("vocab+phrases", OUT / "personal_nbest_bias_phr.json")):
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        tot = {m: 0.0 for m in M}; den = {m: 0.0 for m in M}; pt = []
        for r in t.itertuples():
            a = ASRResult(**d[r.path])
            e, ln = errs(r.reference, a.hypotheses[0].text)
            for m in M:
                tot[m] += e[m]; den[m] += ln[m]
        ab[nm] = {m: tot[m] / den[m] for m in M}
        ab[nm]["prompted"] = sum(bool(json.loads(p.read_text(encoding="utf-8"))[r.path].get("prompt_text")) for r in t.itertuples())
    out["bias_ab_personal_top1"] = ab
    REPORT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n", "gap_closed", "improved_worsened", "latency_ms", "fallbacks", "production_skip", "best_two", "bias_ab_personal_top1")}, indent=1))
    print(json.dumps(out["pooled_rates"]["all"], indent=1))
    print(json.dumps(out["paired_bootstrap"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["decode", "correct", "report"])
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--bias-ab", action="store_true")
    a = ap.parse_args()
    {"decode": decode, "correct": correct_stage, "report": report}[a.stage](a)
