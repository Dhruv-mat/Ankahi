"""Quality bar on the user's HELD-OUT data (independent evaluator).  One command:

    PYTHONIOENCODING=utf-8 py -3.11 -m uv run python -m eval.quality_bar [--render-only] [--skip phrasebank,lora,router]

1. Phrase bank (eval/phrasebank_manifest.csv): enrol take k, query take 3-k (both directions, 44 queries, 22-phrase bank).
   Audio (WavLM L9, mean-pool + DTW), visual (Auto-AVSR worker), fused with fusion parameters tuned by leave-one-PHRASE-out CV
   (the query's own phrase never contributes to tuning), plus fused with the untouched production defaults. Wilson 95 % CIs
   and a phrase-clustered bootstrap CI (the two directions of one phrase are not independent).
2. Personal LoRA: held-out ablation recomputed from scratch (own WER code, own paired bootstrap), compared with
   logs/personal_ablation.json.
3. Router (ankahi.router.route) on held-out personal clips + the 60 older eval clips + generated silence/noise snippets
   (+ phrase-bank take-2 queries against a temporary take-1 bank): filler / hallucination-loop counts, tier distribution.
4. Per-stage latency (asr / match / correct / total) from the router runs.

Writes logs/quality_bar.json (no transcripts, derived numbers only), docs/charts/phrasebank_quality.png, and (via `inject`,
also called from eval.run_all) the "Quality bar (held-out user data)" section of docs/results.md + key `quality_bar` of
docs/results.json.  User audio/video never leaves data/; nothing is copied into the repo.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
TMP_BANK = ROOT / "data" / "tmp_quality_bar_bank"  # gitignored; the router run never touches the user's real bank
os.environ["ANKAHI_PHRASEBANK_DIR"] = str(TMP_BANK)  # must be set before ankahi.match.bank is imported
os.environ["ANKAHI_CLOUD_RETRY"] = "0"  # keep the user's (derived) text local: no OpenAI retry if Ollama times out

import numpy as np  # noqa: E402

OUT_JSON = ROOT / "logs" / "quality_bar.json"
RESULTS_MD = ROOT / "docs" / "results.md"
RESULTS_JSON = ROOT / "docs" / "results.json"
CHART = ROOT / "docs" / "charts" / "phrasebank_quality.png"
MD_START, MD_END = "<!-- quality_bar:start -->", "<!-- quality_bar:end -->"
VCACHE = ROOT / "data" / "visual_feats" / "phrasebank"
ACACHE = ROOT / "data" / "match_cache" / "quality_bar"
BAR_TOP1, BAR_TOP3 = 0.75, 0.90


# ------------------------------------------------------------------ small stats helpers
def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0.0, c - h)), 3), round(float(min(1.0, c + h)), 3)]


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def pci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}) [{100 * lo:.0f}-{100 * hi:.0f}]"


def cluster_boot(hit1: np.ndarray, hit3: np.ndarray, clusters: np.ndarray, B: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    by = {c: np.where(clusters == c)[0] for c in ids}
    a1, a3 = [], []
    for _ in range(B):
        pick = rng.choice(ids, len(ids))
        idx = np.concatenate([by[c] for c in pick])
        a1.append(hit1[idx].mean())
        a3.append(hit3[idx].mean())
    f = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    return {"top1_ci95": f(a1), "top3_ci95": f(a3)}


# ------------------------------------------------------------------ 1. phrase bank
def _audio_layers(path: Path, seg: np.ndarray, F) -> dict:
    ACACHE.mkdir(parents=True, exist_ok=True)
    cp = ACACHE / f"{path.parent.name}_{path.stem}_L{F.LAYER}.npz"
    mt = path.stat().st_mtime
    if cp.exists():
        z = np.load(cp)
        if float(z["mtime"]) == mt:
            return {F.LAYER: z["x"].astype(np.float32)}
    L = F.wavlm_layers(seg, [F.LAYER])
    np.savez(cp, x=L[F.LAYER].astype(np.float16), mtime=mt)
    return L


def part_phrasebank() -> dict:
    from ankahi.match import features as F
    from ankahi.match import protocol as P
    from ankahi.match.bank import DEFAULT_PARAMS
    from ankahi.match.fusion import visual_weight
    from ankahi.router import MATCH_MIN_MARGIN, MATCH_MIN_Z
    from ankahi.visual import avsr_client

    rows = [r for r in csv.DictReader(open(ROOT / "eval/phrasebank_manifest.csv", encoding="utf-8")) if r.get("path")]
    lang_of = {r["phrase_id"]: r["lang"] for r in rows}
    worker_up = avsr_client.is_up()
    items, framing, vstatus = [], [], {"worker_up": worker_up, "failed": []}
    for r in rows:
        p = ROOT / r["path"]
        audio = F.load_audio(p)
        seg, _ = F.trim(audio)
        v, r_v, st = None, 0.0, {}
        vp = ROOT / r["video_path"] if r.get("video_path") else None
        if worker_up and vp is not None and vp.exists():
            try:
                res = avsr_client.features(vp, out_dir=VCACHE / r["phrase_id"])
                st = res.get("stats") or {}
                if res.get("ok"):
                    v, r_v = np.load(res["feats_path"]).astype(np.float32), F.visual_reliability(st)
                else:
                    vstatus["failed"].append(f"{r['phrase_id']}/take{r['take']}: no face")
            except Exception as e:  # noqa: BLE001
                vstatus["failed"].append(f"{r['phrase_id']}/take{r['take']}: {type(e).__name__}")
        framing.append({"clip": f"{r['phrase_id']}/take{r['take']}", "frames": st.get("frames"),
                        "frames_with_face": st.get("frames_with_face"), "detect_rate": st.get("detect_rate"),
                        "mouth_in_frame_rate": st.get("mouth_in_frame_rate"), "mouth_y_median": st.get("mouth_y_median")})
        f = F.build(audio, F.SR, v_frames=v, r_v=r_v, audio_layers=_audio_layers(p, seg, F))
        items.append({"group": "all", "phrase_id": r["phrase_id"], "text": r["reference"], "cond": f"take{r['take']}", "feats": f})
    fr = [x for x in framing if x["frames"]]
    tot = sum(x["frames"] for x in fr)
    mir = np.array([x["mouth_in_frame_rate"] for x in fr], float)
    framing_sum = {
        "n_videos": len(framing), "n_with_stats": len(fr), "total_frames": tot,
        "face_detected_frames_pct": round(100 * sum(x["frames_with_face"] for x in fr) / max(1, tot), 1),
        "mouth_in_frame_pct_pooled": round(100 * float((mir * np.array([x["frames"] for x in fr])).sum() / max(1, tot)), 1),
        "mouth_in_frame_per_clip": {"min": round(float(mir.min()), 3), "median": round(float(np.median(mir)), 3), "max": round(float(mir.max()), 3)} if len(mir) else {},
        "clips_mouth_in_frame_ge_50pct": int((mir >= 0.5).sum()), "clips_mouth_in_frame_lt_90pct": int((mir < 0.9).sum()),
        "old_videos_reference": "docs/match-notes.md: mouth in frame for 0-9 % of frames (hi 0 %, en normal 8.8 %)",
        "mean_mouth_y_median": round(float(np.mean([x["mouth_y_median"] for x in fr if x["mouth_y_median"] is not None])), 3) if fr else None,
    }
    trials = P.make_trials(items)
    for t in trials:
        t["lang"] = lang_of[t["phrase_id"]]
    n = len(trials)
    clusters = np.array([t["phrase_id"] for t in trials])
    out_modes: dict = {}

    def summ(rk, name, idx=None):
        sel = [i for i in range(n) if idx is None or i in idx]
        r = np.array([rk[i] for i in sel if rk[i] is not None])
        if r.size == 0:
            return {"n": 0}
        k1, k3 = int((r == 0).sum()), int((r < 3).sum())
        d = {"n": int(r.size), "top1": round(k1 / r.size, 3), "top3": round(k3 / r.size, 3), "k1": k1, "k3": k3,
             "top1_wilson95": wilson(k1, r.size), "top3_wilson95": wilson(k3, r.size),
             "mrr": round(float((1 / (r + 1)).mean()), 3)}
        if idx is None:
            ok = np.array([rk[i] is not None for i in range(n)])
            rr = np.array([rk[i] if rk[i] is not None else 99 for i in range(n)])
            d.update(cluster_boot((rr == 0)[ok], (rr < 3)[ok], clusters[ok]))
        return d

    rks = {m: P.ranks(trials, m) for m in ("audio_mean", "audio_dtw", "visual_mean", "visual_dtw")}
    rks["fused_default_params"] = P.ranks(trials, "fused", DEFAULT_PARAMS)
    t0 = time.time()
    rks["fused_lopo_cv"], folds = P.cv(trials, key="phrase_id")  # leave-one-phrase-out
    cv_s = round(time.time() - t0, 1)
    for m, rk in rks.items():
        out_modes[m] = summ(rk, m)
        out_modes[m]["by_lang"] = {lg: summ(rk, m, {i for i, t in enumerate(trials) if t["lang"] == lg}) for lg in ("hi", "en")}
        out_modes[m]["by_direction"] = {d: summ(rk, m, {i for i, t in enumerate(trials) if t["enrol"] == d}) for d in sorted({t["enrol"] for t in trials})}
    # fusion-params stability across folds
    pstab = {k: sorted({str(f[k]) for f in folds.values()}) for k in ("w_max", "slope", "q0", "audio_scorer", "visual_scorer")}
    # quality bins (tertiles of query audio quality q_a)
    qa = np.array([t["q_a"] for t in trials])
    edges = np.quantile(qa, [0, 1 / 3, 2 / 3, 1])
    bins = []
    for j in range(3):
        lo, hi = edges[j], edges[j + 1]
        idx = {i for i in range(n) if (qa[i] >= lo and (qa[i] < hi or (j == 2 and qa[i] <= hi)))}
        row = {"bin": ["low", "mid", "high"][j], "q_a_range": [round(float(lo), 3), round(float(hi), 3)], "n": len(idx)}
        for m in ("audio_dtw", "visual_mean", "fused_lopo_cv"):
            s = summ(rks[m], m, idx)
            row[m] = {k: s.get(k) for k in ("top1", "top3", "k1", "k3", "n")}
        bins.append(row)
    # router acceptance gate on the fused (default-params) z scores
    gate = {"MATCH_MIN_Z": MATCH_MIN_Z, "MATCH_MIN_MARGIN": MATCH_MIN_MARGIN}
    acc_n = acc_ok = 0
    for t in trials:
        za, zv = t["za"], t["zv"]
        if za is None:
            continue
        if zv is None:
            s = za[DEFAULT_PARAMS.audio_scorer]
        else:
            w = visual_weight(t["q_a"], t["r_v"], DEFAULT_PARAMS)
            s = (1 - w) * za[DEFAULT_PARAMS.audio_scorer] + w * zv[DEFAULT_PARAMS.visual_scorer]
        o = np.sort(s)[::-1]
        if o[0] >= MATCH_MIN_Z and o[0] - o[1] >= MATCH_MIN_MARGIN:
            acc_n += 1
            acc_ok += int(int(np.argmax(s)) == t["label"])
    gate.update({"accepted": acc_n, "of": n, "precision_of_accepted": round(acc_ok / acc_n, 3) if acc_n else None,
                 "note": "router acceptance gate (z>=MIN_Z and margin>=MIN_MARGIN) applied to the default-params fused scores"})
    f_cv = out_modes["fused_lopo_cv"]
    return {
        "protocol": "enrol take1 / query take2 and reverse; 22-phrase bank; one speaker; ALL clips simulated (mumbled)",
        "n_clips": len(items), "n_phrases": len({i["phrase_id"] for i in items}), "n_queries": n,
        "chance_top1": round(1 / 22, 3), "chance_top3": round(3 / 22, 3),
        "framing": framing_sum, "framing_per_clip": framing, "visual_status": vstatus,
        "modes": out_modes, "fusion_param_values_across_lopo_folds": pstab, "lopo_cv_seconds": cv_s,
        "quality_bins": bins, "mean_q_a": round(float(qa.mean()), 3), "mean_r_v": round(float(np.mean([t["r_v"] for t in trials])), 3),
        "router_gate": gate,
        "verdict": {
            "top1_bar": BAR_TOP1, "top3_bar": BAR_TOP3,
            "headline_path": "fused (LOPO-CV)",
            "pass_point_estimate": bool(f_cv["top1"] >= BAR_TOP1 and f_cv["top3"] >= BAR_TOP3),
            "pass_wilson_lower_bound": bool(f_cv["top1_wilson95"][0] >= BAR_TOP1 and f_cv["top3_wilson95"][0] >= BAR_TOP3),
            "any_modality_passes_point": [m for m, s in out_modes.items() if s.get("top1", 0) >= BAR_TOP1 and s.get("top3", 0) >= BAR_TOP3],
        },
    }


# ------------------------------------------------------------------ 2. personal LoRA
LORA_ROWS = {"hi": [("base", None), ("VAANI_HI", "VAANI_HI"), ("DHRUV_HI", "DHRUV_HI"), ("DHRUV_HI_VAANI", "DHRUV_HI_VAANI")],
             "en": [("base", None), ("DHRUV_EN", "DHRUV_EN")]}


def _errs(ref: str, hyp: str, lang: str) -> tuple[int, int, int, int]:
    import jiwer
    from ankahi.asr.metrics import normalize

    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not r:
        return (0, 0, 0, 0)
    nw, nc = len(r.split()), len(r)
    if not h:
        return (nw, nw, nc, nc)
    w, c = jiwer.process_words(r, h), jiwer.process_characters(r, h)
    return (w.substitutions + w.deletions + w.insertions, nw, c.substitutions + c.deletions + c.insertions, nc)


def _corpus(E: np.ndarray, idx) -> float:
    return float(E[idx, 0].sum() / E[idx, 1].sum())


def _boot(Ea: np.ndarray, Eb: np.ndarray, B: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(Ea)
    ds = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        ds[i] = _corpus(Ea, idx) - _corpus(Eb, idx)
    a = np.arange(n)
    d = _corpus(Ea, a) - _corpus(Eb, a)
    ci = [round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)]
    wa, wb = Ea[:, 0] / Ea[:, 1], Eb[:, 0] / Eb[:, 1]
    return {"delta_wer": round(d, 4), "ci95": ci, "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
            "clips_better_worse_same": [int((wa < wb).sum()), int((wa > wb).sum()), int((wa == wb).sum())], "n": n}


def part_lora() -> dict:
    import soundfile as sf

    os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"  # score every adapter regardless of its own use_adapter flag
    from ankahi.asr import models, transcribe
    from ankahi.asr.metrics import normalize
    from ankahi.match import features as F

    man = list(csv.DictReader(open(ROOT / "eval/personal_manifest.csv", encoding="utf-8")))
    sent = {r["id"]: r for r in csv.DictReader(open(ROOT / "eval/personal_sentences.csv", encoding="utf-8"))}
    test = [r for r in man if sent[r["sentence_id"]]["split"] == "test"]
    train = [r for r in man if sent[r["sentence_id"]]["split"] != "test"]
    old = list(csv.DictReader(open(ROOT / "eval/manifest.csv", encoding="utf-8")))
    pb = list(csv.DictReader(open(ROOT / "eval/phrase_bank.csv", encoding="utf-8")))
    # leakage: same normalised text in test and anything the adapters could have seen / been tuned on
    leak = {}
    for lg in ("hi", "en"):
        tt = {normalize(r["reference"], lg) for r in test if r["lang"] == lg}
        leak[lg] = {"test_refs": len(tt),
                    "also_in_personal_train_refs": len(tt & {normalize(r["reference"], lg) for r in train if r["lang"] == lg}),
                    "also_in_phrasebank_texts": len(tt & {normalize(r["text"], lg) for r in pb if r["lang"] == lg}),
                    "also_in_older_eval_refs": len(tt & {normalize(r["reference"], lg) for r in old if r["lang"] == lg})}
    ids_eng = None
    lm = ROOT / "data/personal/lora_manifest.csv"
    if lm.exists():
        lmr = [r for r in csv.DictReader(open(lm, encoding="utf-8")) if r["split"] == "test"]
        ids_eng = sorted(r["sentence_id"] for r in lmr)
        same = ids_eng == sorted(r["sentence_id"] for r in test)
    else:
        same = None
    res: dict = {"n_test": {lg: sum(r["lang"] == lg for r in test) for lg in ("hi", "en")},
                 "test_set_identical_to_engineer_lora_manifest_test": same, "leakage_check": leak,
                 "test_speaker": sorted({r["speaker"] for r in test}), "test_style": sorted({r["style"] for r in test}), "langs": {}}
    E: dict = {}
    t0 = time.time()
    for lg in ("hi", "en"):
        rows = [r for r in test if r["lang"] == lg]
        clips = [(F.load_audio(ROOT / r["path"]), r["reference"]) for r in rows]
        res["langs"][lg] = {"rows": {}}
        for name, uid in LORA_ROWS[lg]:
            if uid and not (ROOT / "data/adapters" / uid / "adapter_config.json").exists():
                res["langs"][lg]["rows"][name] = {"missing_adapter": True}
                continue
            rec1, recw, recc, seen, unrel = [], [], [], set(), 0
            for a, ref in clips:
                r = transcribe(a, lg, user_id=uid, n_best=5)
                hy = [h.text for h in r.hypotheses] or [""]
                e = [_errs(ref, h, lg) for h in hy]
                rec1.append(e[0])
                recw.append(min(e, key=lambda x: x[0] / max(1, x[1]))[:2])
                recc.append(min(e, key=lambda x: x[2] / max(1, x[3]))[2:])
                seen.add(str(r.adapter_id))
                unrel += int(not r.reliable)
            A1, Aw, Ac = np.array(rec1, float), np.array(recw, float), np.array(recc, float)
            E[(lg, name)] = A1
            allx = np.arange(len(clips))
            res["langs"][lg]["rows"][name] = {
                "wer": round(_corpus(A1, allx), 4), "cer": round(float(A1[:, 2].sum() / A1[:, 3].sum()), 4),
                "wer_best5": round(_corpus(Aw, allx), 4), "cer_best5": round(float(Ac[:, 0].sum() / Ac[:, 1].sum()), 4),
                "n_clips": len(clips), "n_ref_words": int(A1[:, 1].sum()), "n_ref_chars": int(A1[:, 3].sum()),
                "adapter_ids_seen": sorted(seen), "n_unreliable": unrel}
            print(f"[lora] {lg} {name} WER {res['langs'][lg]['rows'][name]['wer']}  {time.time() - t0:.0f}s", flush=True)
        res["langs"][lg]["paired_vs_base"] = {nm: _boot(E[(lg, nm)], E[(lg, "base")]) for nm, uid in LORA_ROWS[lg] if uid and (lg, nm) in E}
        models.unload()
    # headline personal adapter per language (declared before looking at the numbers: the live 'dhruv' alias)
    pers = {"hi": "DHRUV_HI_VAANI", "en": "DHRUV_EN"}
    Ea = np.vstack([E[("hi", pers["hi"])], E[("en", pers["en"])]])
    Eb = np.vstack([E[("hi", "base")], E[("en", "base")]])
    res["pooled_live_adapter_vs_base"] = {**_boot(Ea, Eb), "note": "hi DHRUV_HI_VAANI + en DHRUV_EN vs base, 15 clips pooled (corpus WER over both languages)"}
    wa, wb = Ea[:, 0] / Ea[:, 1], Eb[:, 0] / Eb[:, 1]
    from math import comb
    b, w_ = int((wa < wb).sum()), int((wa > wb).sum())
    m = b + w_
    res["pooled_live_adapter_vs_base"]["sign_test_p_two_sided"] = round(min(1.0, 2 * sum(comb(m, i) for i in range(0, min(b, w_) + 1)) / 2 ** m), 3) if m else 1.0
    # compare with the engineer's log
    cmp_ = {"log": "logs/personal_ablation.json", "max_abs_diff_wer": 0.0, "max_abs_diff_cer": 0.0, "rows_compared": 0, "mismatch": []}
    lp = ROOT / "logs/personal_ablation.json"
    if lp.exists():
        eng = json.loads(lp.read_text(encoding="utf-8"))["primary"]
        for lg in ("hi", "en"):
            for nm, row in res["langs"][lg]["rows"].items():
                er = eng[lg]["rows"].get(nm)
                if not er or "wer" not in row:
                    continue
                cmp_["rows_compared"] += 1
                dw, dc = abs(er["wer"] - row["wer"]), abs(er["cer"] - row["cer"])
                cmp_["max_abs_diff_wer"] = max(cmp_["max_abs_diff_wer"], round(dw, 4))
                cmp_["max_abs_diff_cer"] = max(cmp_["max_abs_diff_cer"], round(dc, 4))
                if dw > 0.0006 or dc > 0.0006:
                    cmp_["mismatch"].append(f"{lg}/{nm}: mine WER {row['wer']} CER {row['cer']} vs log WER {er['wer']} CER {er['cer']}")
    res["vs_engineer_log"] = cmp_
    for lg in ("hi", "en"):
        adm = json.loads(lp.read_text(encoding="utf-8")).get("adapter_meta", {}) if lp.exists() else {}
        res["langs"][lg]["adapter_use_flag"] = {nm: adm.get(nm, {}).get("use_adapter") for nm, uid in LORA_ROWS[lg] if uid}
    ph, pe = res["langs"]["hi"]["paired_vs_base"]["DHRUV_HI_VAANI"], res["langs"]["en"]["paired_vs_base"]["DHRUV_EN"]
    pool = res["pooled_live_adapter_vs_base"]
    res["verdict"] = {
        "rule": "'clear margin' = paired-bootstrap 95 % CI of delta WER (personal minus base) entirely below 0",
        "hi_clear": bool(ph["ci95"][1] < 0), "en_clear": bool(pe["ci95"][1] < 0), "pooled_clear": bool(pool["ci95"][1] < 0),
        "point_direction_favours_personal": bool(ph["delta_wer"] < 0 and pe["delta_wer"] < 0 and pool["delta_wer"] < 0),
    }
    return res


# ------------------------------------------------------------------ 3/4. router: filler / hallucination, tiers, latency
FILLER = {"um", "uh", "umm", "uhh", "uhm", "hmm", "hm", "mm", "mmm", "mhm", "ah", "aah", "oh", "ooh", "er", "erm", "huh", "eh", "hmmm",
          "हम्म", "हम", "हूँ", "हं", "उम्म", "उम", "अं", "अंं", "आह", "आ", "ऊं", "ऐं", "ह्म", "हम्म्", "ம்ம்", "ம்", "ஆ", "ஓ"}
HALLU = ["thanks for watching", "thank you for watching", "please subscribe", "subscribe to", "like and subscribe",
         "subtitles by", "amara.org", "see you in the next", "transcribed by", "धन्यवाद", "देखने के लिए", "सब्सक्राइब",
         "अगले वीडियो", "अगली बार", "பார்த்ததற்கு நன்றி", "சப்டைட்டில்"]
SOFT_HALLU = ["thank you", "thanks", "bye"]  # plausible real speech: only flagged when the reference does not contain it


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    return re.sub(r"[^\w\s]", " ", t).strip()


def classify_text(text: str, ref: str) -> list[str]:
    """Independent filler / hallucination detectors (not the project's guard)."""
    flags = []
    t, r = _norm(text), _norm(ref)
    if not t:
        return flags
    toks = t.split()
    if all(w in FILLER for w in toks) and not all(w in FILLER for w in r.split() if w):
        flags.append("filler_only")
    for p in HALLU:
        if p in t and p not in r:
            flags.append(f"known_hallucination[{p}]")
    for p in SOFT_HALLU:
        if re.search(rf"\b{re.escape(p)}\b", t) and p not in r:
            flags.append(f"known_hallucination[{p}]")
    run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            flags.append("word_loop")
            break
    for n in (2, 3):
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        for i in range(len(grams) - 3 * n + 1):
            if all(grams[i + j * n] == grams[i] for j in range(3)):
                flags.append(f"{n}gram_loop")
                break
    raw = t.encode("utf-8")
    if len(raw) >= 40 and len(raw) / max(1, len(gzip.compress(raw))) > 2.4:
        flags.append("gzip_ratio_gt_2.4")
    if len(toks) >= 6 and max(toks.count(w) for w in set(toks)) / len(toks) > 0.5:
        flags.append("one_word_majority")
    return sorted(set(flags))


def gen_noise(sr: int = 16000, secs: float = 3.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    n = int(sr * secs)
    db = lambda x, d: x * (10 ** (d / 20) / (np.abs(x).max() + 1e-12))  # noqa: E731 peak-normalise to d dBFS
    white = rng.standard_normal(n)
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
    pink = np.fft.irfft(f, n)
    t = np.arange(n) / sr
    hum = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 100 * t) + 0.2 * np.sin(2 * np.pi * 150 * t)
    breath = pink * (0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t)) ** 2
    clicks = db(white, -55)
    for k in rng.integers(0, n - 200, 12):
        clicks[k:k + 40] += db(rng.standard_normal(40), -20) * np.hanning(40)
    return {"silence_digital": np.zeros(n, np.float32), "room_noise_-55dB": db(white, -55), "white_noise_-35dB": db(white, -35),
            "pink_noise_-30dB": db(pink, -30), "hum_50hz_-30dB": db(hum + 0.05 * white, -30), "breathing_like_-30dB": db(breath, -30),
            "keyboard_clicks": clicks}


def _pctl(v, q):
    return round(float(np.percentile(v, q)), 1) if len(v) else None


def part_router(pb_res: dict | None) -> dict:
    os.environ.pop("ANKAHI_ASR_FORCE_ADAPTERS", None)  # production behaviour: adapters per their own use_adapter flag
    from ankahi.api import stages
    from ankahi.asr import models
    from ankahi.match import bank as bank_mod
    from ankahi.match import features as F
    from ankahi.router import route

    sent = {r["id"]: r for r in csv.DictReader(open(ROOT / "eval/personal_sentences.csv", encoding="utf-8"))}
    pman = [r for r in csv.DictReader(open(ROOT / "eval/personal_manifest.csv", encoding="utf-8")) if sent[r["sentence_id"]]["split"] == "test"]
    oman = list(csv.DictReader(open(ROOT / "eval/manifest.csv", encoding="utf-8")))
    jobs = []  # (group, id, lang, audio, reference)
    for i, r in enumerate(pman):
        jobs.append(("personal_heldout", f"p{i:02d}_{r['lang']}", r["lang"], F.load_audio(ROOT / r["path"]), r["reference"]))
    for i, r in enumerate(oman):
        jobs.append(("older_eval_" + r["condition"], f"o{i:02d}_{r['lang']}", r["lang"], F.load_audio(ROOT / r["path"]), r["reference"]))
    noise = gen_noise()
    for lg in ("hi", "en"):
        for k, a in noise.items():
            jobs.append(("noise_silence", f"{k}_{lg}", lg, a.astype(np.float32), ""))
    # temporary bank (take 1 of every phrase, audio only) for the phrase-bank-tier runs on take 2
    pbrows = [r for r in csv.DictReader(open(ROOT / "eval/phrasebank_manifest.csv", encoding="utf-8")) if r.get("path")]
    have_bank = False
    if pbrows:
        import shutil

        shutil.rmtree(TMP_BANK, ignore_errors=True)
        bk = bank_mod.PhraseBank(TMP_BANK)
        for r in pbrows:
            if r["take"] == "1":
                a = F.load_audio(ROOT / r["path"])
                bk.add(r["phrase_id"], r["reference"], F.build(a, F.SR))
        have_bank = True
    # run order: bank-less groups first (stages._banks only caches once meta.json exists), then the bank group
    stages.warmup()
    recs: list[dict] = []
    last = {"lang": None}

    def run(group: str, jid: str, lg: str, audio, ref: str, warm: bool = False):
        t0 = time.perf_counter()
        switch = last["lang"] is not None and last["lang"] != lg
        last["lang"] = lg
        r = route(audio, lg, user_id="dhruv")
        wall = (time.perf_counter() - t0) * 1000
        if warm:
            return
        tm = {t.stage: t.ms for t in r.timings}
        texts = {"final": r.sentence, "asr_top1": r.asr.hypotheses[0].text, **{f"cand{i}": c for i, c in enumerate(r.candidates)}}
        flags = {k: classify_text(v, ref) for k, v in texts.items() if v}
        rec = {"group": group, "id": jid, "lang": lg, "tier": r.tier, "backend": r.correction.backend, "needs_confirm": r.needs_confirm,
               "confidence": round(float(r.confidence), 3), "final_empty": not r.sentence.strip(), "no_speech": bool(r.correction.no_speech),
               "lang_switch": switch, "asr_reliable": bool(r.asr.reliable), "reject_reason": r.asr.reject_reason, "adapter": r.asr.adapter_id, "n_cands": len(r.candidates),
               "ms": {"asr": tm.get("asr"), "match": tm.get("match"), "correct": tm.get("correct"), "total": round(wall, 1)},
               "flag_final": flags.get("final", []), "flags_any": {k: v for k, v in flags.items() if v}}
        if ref:
            rn = _norm(ref)
            rec["final_exact"] = _norm(r.sentence) == rn
            rec["ref_in_cands"] = any(_norm(c) == rn for c in r.candidates)
        recs.append(rec)

    bylang = {}
    for j in jobs:
        bylang.setdefault(j[2], []).append(j)
    for lg in ("hi", "en"):
        w = next(j for j in bylang[lg] if j[0] == "personal_heldout")
        run(*w, warm=True)
    last["lang"] = "en"  # warm-up ended on en; the timed loop starts on hi, i.e. with one language switch
    t_all = time.time()
    for lg in ("hi", "en"):
        for j in bylang[lg]:
            run(*j)
        print(f"[router] {lg} done {len(recs)} recs {time.time() - t_all:.0f}s", flush=True)
    n_bank = 0
    if have_bank:
        stages._banks.clear()
        for lg in ("hi", "en"):
            for r in pbrows:
                if r["take"] == "2" and r["lang"] == lg:
                    run("phrasebank_take2_with_take1_bank", f"{r['phrase_id']}", lg, F.load_audio(ROOT / r["path"]), r["reference"])
                    n_bank += 1
        print(f"[router] bank group done {len(recs)} recs {time.time() - t_all:.0f}s", flush=True)
    models.unload()
    import shutil
    shutil.rmtree(TMP_BANK, ignore_errors=True)

    def agg(rs: list[dict]) -> dict:
        tiers: dict = {}
        for x in rs:
            tiers[x["tier"]] = tiers.get(x["tier"], 0) + 1
        lat = {}
        for k in ("asr", "match", "correct", "total"):
            v = [x["ms"][k] for x in rs if x["ms"].get(k) is not None]
            lat[k] = {"n": len(v), "p50_ms": _pctl(v, 50), "p95_ms": _pctl(v, 95), "max_ms": _pctl(v, 100)}
        steady = [x for x in rs if not x["lang_switch"]]
        for k in ("asr", "total"):
            v = [x["ms"][k] for x in steady if x["ms"].get(k) is not None]
            lat[k + "_steady"] = {"n": len(v), "p50_ms": _pctl(v, 50), "p95_ms": _pctl(v, 95), "max_ms": _pctl(v, 100)}
        return {"n": len(rs), "n_lang_switch": len(rs) - len(steady), "tiers": tiers, "latency": lat,
                "over_3s_steady": sum(x["ms"]["total"] > 3000 for x in steady),
                "final_flagged": sum(bool(x["flag_final"]) for x in rs), "any_text_flagged": sum(bool(x["flags_any"]) for x in rs),
                "final_empty": sum(x["final_empty"] for x in rs),
                "over_3s_total": sum(x["ms"]["total"] > 3000 for x in rs)}

    groups = sorted({x["group"] for x in recs})
    speech = [x for x in recs if x["group"] != "noise_silence"]
    noise_r = [x for x in recs if x["group"] == "noise_silence"]
    out = {
        "n_runs": len(recs), "user_id": "dhruv", "env_force_adapters": False,
        "by_group": {g: agg([x for x in recs if x["group"] == g]) for g in groups},
        "all_speech": agg(speech), "noise_silence": agg(noise_r), "all": agg(recs),
        "noise_false_speech": sum(not x["final_empty"] for x in noise_r),
        "noise_nonempty": [{"id": x["id"], "tier": x["tier"], "reject_reason": x["reject_reason"], "confidence": x["confidence"], "needs_confirm": x["needs_confirm"]}
                           for x in noise_r if not x["final_empty"]],
        "over_3s": [{"group": x["group"], "id": x["id"], "lang_switch": x["lang_switch"], "ms": x["ms"]} for x in recs if x["ms"]["total"] > 3000], "noise_not_tier_none": sum(x["tier"] != "none" for x in noise_r),
        "speech_tier_none": sum(x["tier"] == "none" for x in speech),
        "flagged_items": [{"group": x["group"], "id": x["id"], "tier": x["tier"], "flag_final": x["flag_final"], "flags_any": x["flags_any"]}
                          for x in recs if x["flags_any"]],
        "tier_none_but_text": sum(x["tier"] == "none" and not x["final_empty"] for x in recs),
        "empty_but_not_none": sum(x["tier"] != "none" and x["final_empty"] for x in recs),
        "adapters_seen": {lg: sorted({str(x["adapter"]) for x in recs if x["lang"] == lg}) for lg in ("hi", "en")},
        "backend_counts": {b: sum(x["backend"] == b for x in recs) for b in sorted({x["backend"] for x in recs})},
        "low_conf_nonempty": sum((x["confidence"] < 0.3 and not x["final_empty"]) for x in speech),
        "bank_group_exact_final": sum(bool(x.get("final_exact")) for x in recs if x["group"].startswith("phrasebank")),
        "bank_group_ref_in_cands": sum(bool(x.get("ref_in_cands")) for x in recs if x["group"].startswith("phrasebank")),
        "bank_group_n": n_bank,
        "detectors": "independent: filler-only token list, known Whisper hallucination phrases, word/2-gram/3-gram loops, gzip ratio>2.4 (>=40 bytes), one-word majority; applied to the final sentence, ASR top-1 and every candidate",
        "latency_note": "wall time of route() per utterance (asr + match + correct); GPU/Ollama shared with the live backend; excludes capture, VAD and TTS",
    }
    (ROOT / "logs" / "quality_bar_router.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in recs), encoding="utf-8")
    return out


# ------------------------------------------------------------------ chart
def chart(pb: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, fg, grid = "#1C1612", "#F3E9DC", "#4a3f35"
    cols = {"audio_dtw": "#c98500", "visual_mean": "#3987e5", "fused_lopo_cv": "#d55181"}
    names = {"audio_dtw": "Audio (DTW)", "visual_mean": "Visual (mean-pool)", "fused_lopo_cv": "Fused (LOPO-CV)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=bg, sharey=True)
    bins = pb["quality_bins"]
    for ax, key, bar, title in ((axes[0], "top1", BAR_TOP1, "Top-1"), (axes[1], "top3", BAR_TOP3, "Top-3")):
        ax.set_facecolor(bg)
        w = 0.26
        for j, m in enumerate(cols):
            for i, b in enumerate(bins):
                v = b[m][key]
                x = i + (j - 1) * w
                ax.bar(x, v, w * 0.92, color=cols[m])
                ax.text(x, v + 0.015, f"{100 * v:.0f}", ha="center", va="bottom", color=fg, fontsize=8)
            ax.text(-0.45 + 0.0, 1.13 - 0.07 * j, "", color=cols[m])
        ax.axhline(bar, color=fg, lw=1, ls="--", alpha=0.7)
        ax.text(2.45, bar + 0.012, f"bar {100 * bar:.0f}%", color=fg, fontsize=8, ha="right")
        ch = pb["chance_top1"] if key == "top1" else pb["chance_top3"]
        ax.axhline(ch, color=fg, lw=0.8, ls=":", alpha=0.5)
        ax.text(2.45, ch + 0.012, f"chance {100 * ch:.0f}%", color=fg, fontsize=8, ha="right", alpha=0.7)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{b['bin']} audio quality\nq_a {b['q_a_range'][0]:.2f}-{b['q_a_range'][1]:.2f}\nn={b['n']}" for b in bins], color=fg, fontsize=8)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, .25, .5, .75, 1.0])
        ax.set_yticklabels(["0", "25", "50", "75", "100"], color=fg, fontsize=8)
        ax.set_title(f"{title} accuracy (%)", color=fg, fontsize=11, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=fg, length=0)
        ax.yaxis.grid(True, color=grid, lw=0.5)
        ax.set_axisbelow(True)
    # direct labels (series names) above the first bin of the top-1 panel
    ax = axes[0]
    for j, m in enumerate(cols):
        ax.text(-0.5 + (j - 1) * 0 + 0.0, 1.12 - 0.085 * j, "", color=cols[m])
    for j, m in enumerate(cols):
        axes[1].text(0.015, 1.14 - 0.075 * j, f"■ {names[m]}", transform=axes[1].transAxes, color=cols[m], fontsize=9, fontweight="bold", va="top")
    fig.suptitle(f"Phrase bank: accuracy vs query audio quality  (22 phrases x 2 takes, mumbled, SIMULATED, one speaker, {pb['n_queries']} queries)",
                 color=fg, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, dpi=160, facecolor=bg)
    plt.close(fig)


# ------------------------------------------------------------------ report
def verdicts(qb: dict) -> list[dict]:
    out = []
    pb, lo, rt = qb.get("phrasebank"), qb.get("lora"), qb.get("router")
    if pb:
        f = pb["modes"]["fused_lopo_cv"]
        v = pb["verdict"]
        ok = v["pass_point_estimate"]
        out.append({"item": f"Phrase bank top-1 >= {100 * BAR_TOP1:.0f}% and top-3 >= {100 * BAR_TOP3:.0f}% (fused, LOPO-CV)",
                    "result": f"top-1 {pci(f['k1'], f['n'])}, top-3 {pci(f['k3'], f['n'])}",
                    "verdict": ("PASS (point estimates; Wilson lower bounds " + ("also clear the bar)" if v["pass_wilson_lower_bound"] else "do not clear it: n=44, one speaker)")) if ok else "FAIL"})
    if lo:
        v = lo["verdict"]
        out.append({"item": "Personal LoRA beats base by a clear margin (held-out, hi n=7, en n=8)",
                    "result": f"hi dWER {lo['langs']['hi']['paired_vs_base']['DHRUV_HI_VAANI']['delta_wer']:+.3f} CI {lo['langs']['hi']['paired_vs_base']['DHRUV_HI_VAANI']['ci95']}; "
                              f"en dWER {lo['langs']['en']['paired_vs_base']['DHRUV_EN']['delta_wer']:+.3f} CI {lo['langs']['en']['paired_vs_base']['DHRUV_EN']['ci95']}; "
                              f"pooled {lo['pooled_live_adapter_vs_base']['delta_wer']:+.3f} CI {lo['pooled_live_adapter_vs_base']['ci95']}",
                    "verdict": "PASS" if v["pooled_clear"] and v["hi_clear"] and v["en_clear"] else
                              ("DIRECTIONAL ONLY: " + ("pooled CI excludes 0, per-language CIs do not" if v["pooled_clear"] else "all CIs include 0") + "; counts as FAIL for 'clear margin'")})
    if rt:
        n_fl = rt["all"]["final_flagged"]
        out.append({"item": "No filler-only / hallucinated-loop transcripts; noise and silence give 'Didn't catch that'",
                    "result": f"{rt['n_runs']} routed utterances: final sentence flagged {n_fl}, any candidate flagged {rt['all']['any_text_flagged']}; "
                              f"noise/silence non-empty output {rt['noise_false_speech']}/{rt['noise_silence']['n']}, tier != none {rt['noise_not_tier_none']}/{rt['noise_silence']['n']}",
                    "verdict": "PASS" if n_fl == 0 and rt["all"]["any_text_flagged"] == 0 and rt["noise_not_tier_none"] == 0 else
                              ("FAIL" if n_fl or rt["noise_not_tier_none"] else "PASS (final sentence); candidates contain flagged text")})
        r1 = (qb.get("router_run1_lighter_gpu_load") or {}).get("all_speech", {}).get("latency", {}).get("total")
        lat = rt["all_speech"]["latency"]["total"]
        st = rt["all_speech"]["latency"]["total_steady"]
        out.append({"item": "Latency: route() total under the 3 s budget (asr + match + correct)",
                    "result": f"speech clips total p50 {lat['p50_ms']} / p95 {lat['p95_ms']} ms (all {rt['all_speech']['n']}); excluding the {rt['all_speech']['n_lang_switch']} language-switch model reloads "
                              f"p50 {st['p50_ms']} / p95 {st['p95_ms']} ms; over 3 s: {rt['all_speech']['over_3s_total']} (steady-state {rt['all_speech']['over_3s_steady']})",
                    "verdict": ("PASS" if (lat["p95_ms"] or 1e9) <= 3000 else ("PASS at p50, FAIL at p95" if (lat["p50_ms"] or 1e9) <= 3000 else "FAIL"))
                              + (f" in this run; earlier run with a lighter shared-GPU load: p50 {r1['p50_ms']} / p95 {r1['p95_ms']} ms" if r1 else "")})
    return out


def build_section(qb: dict) -> list[str]:
    L = [MD_START, "", "## Quality bar (held-out user data)", "",
         f"> One speaker (the author). **All phrase-bank, personal and older clips are simulated impairments** (mumbled / whispered / slurred acted), "
         f"not patients. Sample sizes are small; CIs are wide. Generated {qb['meta']['generated']} by `uv run python -m eval.quality_bar` "
         f"(raw: `logs/quality_bar.json`, `logs/quality_bar_router.jsonl`; no transcripts stored).", ""]
    vs = verdicts(qb)
    if vs:
        L += ["### Verdicts", "", "| Bar item | Result | Verdict |", "|---|---|---|"]
        L += [f"| {v['item']} | {v['result']} | **{v['verdict']}** |" for v in vs] + [""]
    pb = qb.get("phrasebank")
    if pb:
        fr = pb["framing"]
        L += ["### 1. Phrase bank (take 1 enrols / take 2 queries and reverse)", "",
              f"{pb['n_clips']} clips, {pb['n_phrases']} phrases (hi+en mixed in one bank), {pb['n_queries']} queries. Chance: top-1 {pct(pb['chance_top1'])}, top-3 {pct(pb['chance_top3'])}. "
              f"Bar: top-1 >= {100 * BAR_TOP1:.0f}%, top-3 >= {100 * BAR_TOP3:.0f}%. The two directions reuse the same 44 clips, so queries are not independent: "
              "Wilson CIs below treat them as independent (optimistic); the phrase-clustered bootstrap column is the more honest interval.", "",
              "**Mouth framing of the new videos (AVSR worker stats)**", "",
              f"- {fr['n_with_stats']}/{fr['n_videos']} videos processed, {fr['total_frames']} frames; face detected in {fr['face_detected_frames_pct']}% of frames; "
              f"mouth in frame in {fr['mouth_in_frame_pct_pooled']}% of frames (pooled); per clip min/median/max "
              f"{fr['mouth_in_frame_per_clip'].get('min')}/{fr['mouth_in_frame_per_clip'].get('median')}/{fr['mouth_in_frame_per_clip'].get('max')}; "
              f"{fr['clips_mouth_in_frame_ge_50pct']}/{fr['n_videos']} clips at >= 50% (counts as fully reliable), {fr['clips_mouth_in_frame_lt_90pct']} below 90%. "
              f"Old videos: {fr['old_videos_reference'].split(': ')[1]}.", ""]
        if pb["visual_status"]["failed"]:
            L += [f"- Visual extraction failed for: {', '.join(pb['visual_status']['failed'])}", ""]
        L += ["| Scorer | Top-1 [Wilson 95%] | Top-1 cluster-boot 95% | Top-3 [Wilson 95%] | Top-3 cluster-boot 95% | hi top-1/top-3 (n) | en top-1/top-3 (n) |",
              "|---|---|---|---|---|---|---|"]
        lab = {"audio_mean": "Audio, mean-pool", "audio_dtw": "Audio, DTW", "visual_mean": "Visual, mean-pool", "visual_dtw": "Visual, DTW",
               "fused_default_params": "Fused, production default params (not tuned here)", "fused_lopo_cv": "**Fused, params tuned by leave-one-phrase-out CV**"}
        for m, nm in lab.items():
            s = pb["modes"][m]
            if not s.get("n"):
                L.append(f"| {nm} | n/a | | | | | |")
                continue
            h, e = s["by_lang"]["hi"], s["by_lang"]["en"]
            L.append(f"| {nm} | {pci(s['k1'], s['n'])} | {[round(100 * x) for x in s['top1_ci95']]} | {pci(s['k3'], s['n'])} | {[round(100 * x) for x in s['top3_ci95']]} | "
                     f"{pct(h.get('top1'))}/{pct(h.get('top3'))} ({h.get('n')}) | {pct(e.get('top1'))}/{pct(e.get('top3'))} ({e.get('n')}) |")
        L += ["", f"Fusion parameters per LOPO fold (distinct values across the {pb['n_phrases']} folds): "
              + "; ".join(f"{k}: {', '.join(v)}" for k, v in pb["fusion_param_values_across_lopo_folds"].items())
              + f". Mean query audio quality q_a {pb['mean_q_a']}, mean visual reliability r_v {pb['mean_r_v']}.", "",
              "**Accuracy by query audio quality (tertiles of q_a)** - chart `docs/charts/phrasebank_quality.png`", "",
              "| Bin | q_a range | n | Audio DTW top-1/top-3 | Visual mean top-1/top-3 | Fused (CV) top-1/top-3 |", "|---|---|---|---|---|---|"]
        for b in pb["quality_bins"]:
            c = lambda m: f"{pct(b[m]['top1'])}/{pct(b[m]['top3'])}"  # noqa: E731
            L.append(f"| {b['bin']} | {b['q_a_range'][0]:.2f}-{b['q_a_range'][1]:.2f} | {b['n']} | {c('audio_dtw')} | {c('visual_mean')} | {c('fused_lopo_cv')} |")
        g = pb["router_gate"]
        L += ["", f"Router acceptance gate (z >= {g['MATCH_MIN_Z']}, margin >= {g['MATCH_MIN_MARGIN']}, default-params fused scores): accepted {g['accepted']}/{g['of']}, "
              f"precision of accepted {pct(g['precision_of_accepted'])}.", "", "![phrase bank accuracy vs audio quality](charts/phrasebank_quality.png)", ""]
    lo = qb.get("lora")
    if lo:
        L += ["### 2. Personal LoRA, held-out sentences (independent recompute)", "",
              f"Held-out = sentences with split=test in `eval/personal_sentences.csv`: hi n={lo['n_test']['hi']}, en n={lo['n_test']['en']} clips, speaker {', '.join(lo['test_speaker'])}, "
              f"style {', '.join(lo['test_style'])} (simulated). Top-1 and oracle best-of-5 WER/CER (normalised as documented), guarded decoder, n-best 5, adapters forced. "
              f"Test set identical to the engineer's: {lo['test_set_identical_to_engineer_lora_manifest_test']}. "
              f"Same-text overlap with training/other sets: {json.dumps(lo['leakage_check'])}. "
              "Not covered by that check: the held-out sentences come from the same recording session and room as the training takes (sentence-held-out, not session-held-out).", "",
              "| Lang | Adapter | WER | CER | oracle WER (best of 5) | oracle CER | dWER vs base [paired boot 95% CI] | clips better/worse/same |", "|---|---|---|---|---|---|---|---|"]
        for lg in ("hi", "en"):
            for nm, r in lo["langs"][lg]["rows"].items():
                if "wer" not in r:
                    L.append(f"| {lg} | {nm} | missing | | | | | |")
                    continue
                pv = lo["langs"][lg]["paired_vs_base"].get(nm)
                d = f"{pv['delta_wer']:+.3f} {pv['ci95']}" if pv else "(reference)"
                bw = "/".join(map(str, pv["clips_better_worse_same"])) if pv else ""
                L.append(f"| {lg} (n={r['n_clips']}, {r['n_ref_words']} words) | {nm} | {pct(r['wer'])} | {pct(r['cer'])} | {pct(r['wer_best5'])} | {pct(r['cer_best5'])} | {d} | {bw} |")
        p = lo["pooled_live_adapter_vs_base"]
        c = lo["vs_engineer_log"]
        L += ["", f"Pooled live adapters (hi DHRUV_HI_VAANI + en DHRUV_EN) vs base, 15 clips: dWER {p['delta_wer']:+.3f}, bootstrap 95% CI {p['ci95']}, clips better/worse/same "
              f"{p['clips_better_worse_same']}, two-sided sign test p = {p['sign_test_p_two_sided']}.",
              f"Agreement with `logs/personal_ablation.json`: {c['rows_compared']} rows compared, max |dWER| {c['max_abs_diff_wer']}, max |dCER| {c['max_abs_diff_cer']}; mismatches: {c['mismatch'] or 'none'}.",
              "The four hi adapters were all scored on the same 7 clips and the best-looking one is the live one, so the hi gain is subject to a mild selection effect "
              "(the engineer states the choice was made on a validation carve-out, not on these clips).", ""]
    rt = qb.get("router")
    if rt:
        L += ["### 3. Router: filler / hallucination check and tier distribution", "",
              f"`ankahi.router.route(..., user_id='dhruv')`, production adapter flags (not forced). {rt['n_runs']} utterances. Detectors are independent of the project's guard: {rt['detectors']}. "
              f"Backends used: {rt['backend_counts']}. Adapters seen: {rt['adapters_seen']}.", "",
              "| Group | N | tiers | final sentence flagged | any text flagged | empty final | route() total p50 / p95 ms |", "|---|---|---|---|---|---|---|"]
        for g, a in list(rt["by_group"].items()) + [("**all speech**", rt["all_speech"]), ("**all**", rt["all"])]:
            t = a["latency"]["total"]
            L.append(f"| {g} | {a['n']} | {a['tiers']} | {a['final_flagged']} | {a['any_text_flagged']} | {a['final_empty']} | {t['p50_ms']} / {t['p95_ms']} |")
        if rt["noise_nonempty"]:
            L += ["", "Noise/silence snippets that produced text: " + "; ".join(f"`{x['id']}` tier {x['tier']}, reject_reason {x['reject_reason']}, conf {x['confidence']}, needs_confirm {x['needs_confirm']}" for x in rt["noise_nonempty"])]
        if rt["over_3s"]:
            L += ["", "Runs over 3 s: " + "; ".join(f"{x['group']}/`{x['id']}`{' (language switch)' if x['lang_switch'] else ''} total {x['ms']['total']} ms (asr {x['ms']['asr']}, correct {x['ms']['correct']})" for x in rt["over_3s"])]
        L += ["", f"Noise/silence snippets ({rt['noise_silence']['n']}): non-empty output {rt['noise_false_speech']}, tier other than none {rt['noise_not_tier_none']}. "
              f"Real speech routed to tier none: {rt['speech_tier_none']}/{rt['all_speech']['n']}. Consistency: tier none with text {rt['tier_none_but_text']}, empty final outside tier none {rt['empty_but_not_none']}. "
              f"Phrase-bank group: final sentence equals the phrase {rt['bank_group_exact_final']}/{rt['bank_group_n']}, phrase among candidates {rt['bank_group_ref_in_cands']}/{rt['bank_group_n']}.", ""]
        if rt["flagged_items"]:
            L += ["Flagged items (ids only):", ""] + [f"- {x['group']} `{x['id']}` tier {x['tier']}: final {x['flag_final']}, other {x['flags_any']}" for x in rt["flagged_items"]] + [""]
        r1 = qb.get("router_run1_lighter_gpu_load")
        if r1:
            l1 = r1["all_speech"]["latency"]
            L += ["Earlier run (same code path, lighter GPU load, before the shared-GPU LoRA training started; 111 utterances): "
                  + "; ".join(f"{k} p50/p95 {l1[k]['p50_ms']}/{l1[k]['p95_ms']} ms" for k in ("asr", "match", "correct", "total"))
                  + f"; speech clips over 3 s: {r1['all_speech']['over_3s_total']}/{r1['all_speech']['n']}. Its filler/loop counts: final sentence flagged {r1['all']['final_flagged']}, any candidate flagged {r1['all']['any_text_flagged']}, "
                  f"noise/silence non-empty {r1['noise_false_speech']}/14. {r1['note']}", ""]
        L += ["### 4. Per-stage latency (ms) on these runs vs the 3 s budget", "",
              rt["latency_note"] + ". Warm-up call per language excluded.", "",
              "| Set | N | asr p50/p95 | match p50/p95 (N) | correct p50/p95 | total p50/p95 | over 3 s |", "|---|---|---|---|---|---|---|"]
        for g, a in [("all speech", rt["all_speech"]), ("noise/silence", rt["noise_silence"])] + list(rt["by_group"].items()):
            l = a["latency"]
            f2 = lambda k: f"{l[k]['p50_ms']} / {l[k]['p95_ms']}"  # noqa: E731
            L.append(f"| {g} | {a['n']} | {f2('asr')} | {f2('match')} ({l['match']['n']}) | {f2('correct')} | {f2('total')} | {a['over_3s_total']} |")
        L.append("")
    L += [MD_END, ""]
    return L


def inject() -> None:
    p = ROOT / "logs" / "quality_bar.json"
    if not p.exists():
        return
    qb = json.loads(p.read_text(encoding="utf-8"))
    qb.setdefault("meta", {"generated": "unknown"})
    qb["verdicts"] = verdicts(qb)
    block = "\n".join(build_section(qb))
    md = RESULTS_MD.read_text(encoding="utf-8") if RESULTS_MD.exists() else "# Ankahi evaluation results\n"
    md = re.sub(re.escape(MD_START) + r".*?" + re.escape(MD_END) + r"\n?", "", md, flags=re.S)
    if "\n## Attribution" in md:
        md = md.replace("\n## Attribution", "\n" + block + "\n## Attribution", 1)
    else:
        md = md.rstrip() + "\n\n" + block
    RESULTS_MD.write_text(md, encoding="utf-8")
    js = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    slim = {k: v for k, v in qb.items()}
    if "phrasebank" in slim:
        slim["phrasebank"] = {k: v for k, v in slim["phrasebank"].items() if k != "framing_per_clip"}
    js["quality_bar"] = slim
    RESULTS_JSON.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of phrasebank,lora,router (previous results kept from logs/quality_bar.json)")
    a = ap.parse_args()
    qb = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    skip = set(a.skip.split(",")) if a.skip else set()
    if not a.render_only:
        for name, fn in (("phrasebank", part_phrasebank), ("lora", part_lora), ("router", lambda: part_router(qb.get("phrasebank")))):
            if name in skip:
                continue
            t0 = time.time()
            qb[name] = fn()
            qb.setdefault("meta", {})["generated"] = time.strftime("%Y-%m-%d %H:%M")
            OUT_JSON.parent.mkdir(exist_ok=True)
            OUT_JSON.write_text(json.dumps(qb, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
            print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    if qb.get("phrasebank"):
        chart(qb["phrasebank"])
    inject()
    for v in verdicts(qb):
        print(f"{v['verdict']}: {v['item']} -> {v['result']}")


if __name__ == "__main__":
    main()
