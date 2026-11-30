"""Item 2 fix suggested by the error analysis: a better top-3 for the patient-pick screen.

    py -3.11 -m uv run python eval/dedup_check.py

The analysis (docs/torgo-errors.md) shows isolated words fail most and the top-3 pick is what recovers them; the demo
showed near-duplicate options ("usually ..." / "usally ...") wasting a slot. Policy A = current `top_candidates`
(exact de-duplication after normalisation). Policy B = also skip a candidate whose normalised text is within a small
character edit distance (<= max(1, 10 % of its length)) of one already kept, so the third option is a different guess.
Top-1 is identical under both (only the alternatives change). The corrector's sentence is approximated by the top
hypothesis (the skip-LLM path), so no LLM runs. Scored: best-of-3 WER strict over
  - TORGO test, 8 speakers, v2 adapters (data/adapters_torgo/<spk>/v2_avg3)
  - the user's 5-fold CV takes, out-of-fold, with the live-recipe fold adapters (sw_seeds_*_avg3)
  - the user's held-out takes with the live v2 adapters, and normal-speech clips (top-1 must not change)
Writes logs/dedup_check.json and docs/top3-dedup.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["ANKAHI_CLOUD_RETRY"] = "0"
os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"

CACHE = ROOT / "data" / "cv" / "dedup"


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def top3(hyps: list[str], lang: str, near: bool) -> list[str]:
    from ankahi.asr.metrics import normalize

    out, keys = [], []
    for t in hyps:
        k = normalize(t.strip(), lang)
        if not k or k in keys:
            continue
        if near and any(lev(k, q) <= max(1, int(0.1 * max(len(k), len(q)))) for q in keys):
            continue
        keys.append(k)
        out.append(t)
        if len(out) >= 3:
            break
    return out


def decode(name: str, items, lang: str, model: str, adapter_dir_for, user_for) -> list[dict]:
    """items: list of (key, audio_loader, ref). Cached per set."""
    from ankahi.asr import adapters, models, transcribe

    cf = CACHE / f"{name}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    out = []
    old = adapters.ADAPTER_DIR
    try:
        for key, load, ref in items:
            adapters.ADAPTER_DIR = adapter_dir_for(key)
            res = transcribe(load(), lang, user_id=user_for(key), n_best=5, model=model)
            out.append({"key": key, "ref": ref, "hyps": [h.text for h in res.hypotheses]})
    finally:
        adapters.ADAPTER_DIR = old
        models.unload()
    CACHE.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def score(recs: list[dict], lang: str) -> dict:
    from ankahi.asr.metrics import normalize, score_all

    E = {"top1": 0.0, "A": 0.0, "B": 0.0}
    N = 0
    changed = 0
    for r in recs:
        n = max(1, len(normalize(r["ref"], lang, "strict").split()))
        h = r["hyps"] or [""]
        a, b = top3(h, lang, False) or [""], top3(h, lang, True) or [""]
        changed += a != b
        E["top1"] += score_all(r["ref"], h[0], lang)["wer_strict"] * n
        E["A"] += min(score_all(r["ref"], x, lang)["wer_strict"] for x in a) * n
        E["B"] += min(score_all(r["ref"], x, lang)["wer_strict"] for x in b) * n
        N += n
    return {"n": len(recs), "top1": round(E["top1"] / N, 4), "best3_current": round(E["A"] / N, 4),
            "best3_neardup": round(E["B"] / N, 4), "lists_changed": changed}


def main() -> None:
    import pandas as pd
    import soundfile as sf
    from asr_torgo_prep import load_audio, read_split

    import eval.cv_personal as cv
    import eval.torgo_v2 as tv

    res = {}
    # TORGO
    recs = []
    for s in tv.SPEAKERS:
        df = read_split(s, "test").reset_index(drop=True)
        aud = load_audio(df)
        items = [(f"{s}:{i}", (lambda a=a: a), ref) for i, (a, ref) in enumerate(zip(aud, df["transcription"]))]
        recs += decode(f"torgo_{s}", items, "en", "turbo", lambda k, s=s: tv.ADIR / s, lambda k: "v2_avg3")
    res["torgo_v2"] = score(recs, "en")
    # user CV (out-of-fold, live recipe)
    takes = cv.load_takes()
    folds = json.loads((ROOT / "eval" / "cv_folds.json").read_text(encoding="utf-8"))
    for lang, cfg, model in (("hi", "sw_seeds_hi_avg3", "indicwhisper-hi"), ("en", "sw_seeds_en_en_avg3", "turbo")):
        t = takes[takes["lang"] == lang]
        items = [(p, (lambda p=p: cv.load_audio(p)), ref) for p, ref in zip(t["path"], t["reference"])]
        fold = {p: folds["langs"][lang][sid] for p, sid in zip(t["path"], t["sentence_id"])}
        recs = decode(f"cv_{lang}", items, lang, model, lambda k: cv.CV_ADAPTERS / cfg / "cand", lambda k: f"fold{fold[k]}")
        res[f"cv_{lang}"] = score(recs, lang)
        man = pd.read_csv(ROOT / "data" / "personal" / "lora_manifest.csv", keep_default_na=False)
        ho = man[(man["lang"] == lang) & (man["split"] == "test")]
        items = [(w, (lambda w=w: sf.read(str(ROOT / w), dtype="float32")[0]), ref) for w, ref in zip(ho["wav"], ho["reference"])]
        recs = decode(f"heldout_{lang}", items, lang, model, lambda k: ROOT / "data" / "adapters", lambda k: f"DHRUV_{lang.upper()}_V2")
        res[f"heldout_{lang}"] = score(recs, lang)
        ev = pd.read_csv(ROOT / "eval" / "manifest.csv", keep_default_na=False)
        nm = ev[(ev["lang"] == lang) & (ev["condition"] == "normal")]
        items = [(p, (lambda p=p: sf.read(str(ROOT / p), dtype="float32")[0]), ref) for p, ref in zip(nm["path"], nm["reference"])]
        recs = decode(f"normal_{lang}", items, lang, model, lambda k: ROOT / "data" / "adapters", lambda k: f"DHRUV_{lang.upper()}_V2")
        res[f"normal_{lang}"] = score(recs, lang)
    (ROOT / "logs" / "dedup_check.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    L = ["# Top-3 near-duplicate filter (item 2 fix from the error analysis)", "",
         "`eval/dedup_check.py`. Best-of-3 WER strict = the right sentence is one of the 3 options the patient can tap. "
         "Current = exact de-duplication; new = also drop options within a small character edit distance of one already "
         "shown. Top-1 is identical by construction.", "",
         "| set | N | top-1 | best-of-3 current | best-of-3 new | lists changed |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {r['n']} | {100 * r['top1']:.1f} % | {100 * r['best3_current']:.1f} % | {100 * r['best3_neardup']:.1f} % | {r['lists_changed']} |")
    (ROOT / "docs" / "top3-dedup.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
