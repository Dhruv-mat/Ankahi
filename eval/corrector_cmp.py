"""Corrector comparison + patient-pick on the 60 real clips (eval/manifest.csv).

Run (fills logs/corr_cmp_{tag}.jsonl from the cached guarded n-best; references are never passed
to correctors):  python -m eval.corrector_cmp run <backend> [tag]
  tag defaults to the backend; e.g. `OPENAI_MODEL=gpt-6-luna ... run openai openai_gpt6`.
build()/section() are pure aggregation over the caches (used by eval.run_all).
Gap closed = (top1 - corrected) / (top1 - oracle) on corpus-level word errors, n/a if top1 == oracle.
Patient-pick: candidates = ankahi.correct.top_candidates(asr, correction, k=3), stored at run time.
"""

from __future__ import annotations

import json
import sys
import time

import jiwer
import numpy as np

from ankahi.asr.metrics import normalize
from eval import cache_nbest as cn
from eval import cache_real

ROOT = cache_real.ROOT
LOGS = ROOT / "logs"
BACKENDS = [("ollama", "ollama", "Gemma 3 12B (local)"), ("openai", "openai", "gpt-5.6-luna (cloud)"),
            ("sarvam", "sarvam", "sarvam-105b (cloud)"), ("openai_gpt6", "openai", "gpt-6-luna (cloud)")]
NOTE = ("Cloud correctors (OpenAI, Sarvam) receive the transcript TEXT n-best (no audio, no reference). "
        "The Sarvam run is an informal comparison of Sarvam's own model (ToS 10.5(a)); its outputs are never used to train anything.")

RECOMMENDATION = ("keep Gemma 3 12B (local) as the default: best overall gap closed (43% vs 30% gpt-5.6-luna, 30% gpt-6-luna, 35% sarvam-105b) at "
                  "~0.8 s p50, free and with no transcript leaving the machine; sarvam-105b (35%, ~0.23 s) is the cloud fallback when the desktop is off. "
                  "Differences are 2-3 clips on N=60 and are not statistically significant; no corrector closes more than about half of the gap.")


def cache_path(tag: str):
    return LOGS / f"corr_cmp_{tag}.jsonl"


def run(backend: str, tag: str | None = None) -> None:
    from ankahi.correct import correct, top_candidates, warmup
    from ankahi.types import ASRResult, Hypothesis, Timing

    tag = tag or backend
    out_p = cache_path(tag)
    recs, done = cn.load_cache(cache_real.NBEST), cn.load_cache(out_p)
    todo = [m for m in cache_real.manifest() if m["path"] in recs and m["path"] not in done]
    print(f"{tag}: {len(done)} cached, {len(todo)} to do", flush=True)
    if backend == "ollama":
        print("ollama warm:", warmup("ollama"), flush=True)
    for i, m in enumerate(todo):
        r = recs[m["path"]]
        asr = ASRResult(lang=r["lang"], hypotheses=[Hypothesis(text=t, score=s, rank=k) for t, s, k in r["hypotheses"]],
                        model_id=r["model_id"], adapter_id=None, timing=Timing(stage="asr", ms=r["asr_ms"]))
        c = correct(asr, [], [], backend=backend, prompt_version="v2")  # no reference text anywhere
        row = {"path": r["path"], "sentence": c.sentence, "confidence": c.confidence, "mode": c.mode, "source_rank": c.source_rank,
               "needs_confirm": c.needs_confirm, "backend": c.backend, "correct_ms": c.timing.ms,
               "candidates": top_candidates(asr, c, k=3), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with out_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{i + 1}/{len(todo)}] {r['path']} {c.backend} {c.mode} {c.timing.ms:.0f} ms", flush=True)


def _we(r: str, h: str) -> int:
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions


def _ce(r: str, h: str) -> int:
    o = jiwer.process_characters(r, h)
    return o.substitutions + o.deletions + o.insertions


def _errs(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not r:
        return 0, 0
    if not h:
        return len(r.split()), len(r)
    return _we(r, h), _ce(r, h)


def _gap(top1: float, oracle: float, corr: float):
    return None if top1 == oracle else (top1 - corr) / (top1 - oracle)


def _cell(rows: list[dict]) -> dict:
    nw = sum(r["nw"] for r in rows) or 1
    nc = sum(r["nc"] for r in rows) or 1
    t1, orc, cor = (sum(r[k] for r in rows) for k in ("w_top1", "w_oracle", "w_corr"))
    t1c, orcc, corc = (sum(r[k] for r in rows) for k in ("c_top1", "c_oracle", "c_corr"))
    n = len(rows)
    return {
        "n": n, "ref_words": nw, "top1_wer": 100 * t1 / nw, "oracle_wer": 100 * orc / nw, "corrected_wer": 100 * cor / nw,
        "top1_cer": 100 * t1c / nc, "oracle_cer": 100 * orcc / nc, "corrected_cer": 100 * corc / nc,
        "gap_closed": _gap(t1, orc, cor), "gap_closed_cer": _gap(t1c, orcc, corc),
        "improved": sum(r["w_corr"] < r["w_top1"] for r in rows), "worsened": sum(r["w_corr"] > r["w_top1"] for r in rows),
        "needs_confirm_rate": sum(r["nconf"] for r in rows) / n,
        "latency_p50_ms": float(np.percentile([r["ms"] for r in rows], 50)),
        "latency_p95_ms": float(np.percentile([r["ms"] for r in rows], 95)),
        "fallback_clips": sum(r["fallback"] for r in rows),
    }


def _pp(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "top1_acc": sum(r["pp1"] == 0 for r in rows) / n, "top3_acc": sum(r["pp3"] == 0 for r in rows) / n,
            "top1_le1": sum(r["pp1"] <= 1 for r in rows) / n, "top3_le1": sum(r["pp3"] <= 1 for r in rows) / n,
            "asr_top1_acc": sum(r["w_top1"] == 0 for r in rows) / n}


def build() -> dict:
    recs = cn.load_cache(cache_real.NBEST)
    man = {m["path"]: m for m in cache_real.manifest()}
    cmp_out: dict = {}
    pp_out: dict = {}
    for tag, backend, label in BACKENDS:
        cache = cn.load_cache(cache_path(tag))
        if not cache:
            continue
        rows = []
        for p, c in cache.items():
            if p not in recs or p not in man:
                continue
            r = recs[p]
            lang, ref = r["lang"], man[p]["reference"]
            we = [_errs(ref, h[0], lang) for h in r["hypotheses"]]
            ce_ = _errs(ref, c["sentence"], lang)
            cands = [_errs(ref, s, lang) for s in c.get("candidates") or [c["sentence"]]]
            rows.append({"lang": lang, "cond": r["condition"], "nw": len(normalize(ref, lang).split()), "nc": len(normalize(ref, lang)),
                         "w_top1": we[0][0], "w_oracle": min(e[0] for e in we), "w_corr": ce_[0],
                         "c_top1": we[0][1], "c_oracle": min(e[1] for e in we), "c_corr": ce_[1],
                         "nconf": bool(c["needs_confirm"]), "ms": c["correct_ms"], "fallback": c["mode"] == "fallback_top1",
                         "pp1": cands[0][0], "pp3": min(e[0] for e in cands)})
        cells, ppc = {}, {}
        for lang in ("hi", "en"):
            for cond in cache_real.ORDER:
                sub = [r for r in rows if r["lang"] == lang and r["cond"] == cond]
                if sub:
                    cells[f"{lang}/{cond}"], ppc[f"{lang}/{cond}"] = _cell(sub), _pp(sub)
            sub = [r for r in rows if r["lang"] == lang]
            if sub:
                cells[f"{lang}/all"], ppc[f"{lang}/all"] = _cell(sub), _pp(sub)
        cells["overall"], ppc["overall"] = _cell(rows), _pp(rows)
        cmp_out[tag] = {"label": label, "backend": backend, "cells": cells}
        pp_out[tag] = {"label": label, "cells": ppc}
    return {"corrector_cmp": cmp_out, "patient_pick": pp_out}


def _g(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def section(cmp_out: dict, pp_out: dict, recommendation: str = "") -> list[str]:
    if not cmp_out:
        return []
    L = ["## Corrector comparison + patient-pick (real clips)", "",
         "> Real recordings, one speaker (the author) simulating impaired speech; N=10 per language x condition, 60 clips. "
         "Same cached guarded n-best for every corrector; prompt v2 (constrained pick), no history, no vocab, no reference text.", "",
         f"> {NOTE}", "",
         "Gap closed = (top-1 WER - corrected WER) / (top-1 WER - oracle WER), corpus-level word errors; n/a when top-1 equals oracle. "
         "Improved/worsened = clips whose WER went down/up vs top-1. Latency is the corrector stage only.", "",
         "### Overall and per language", "",
         "| Corrector | Scope | N | top-1 WER | oracle WER | corrected WER | gap closed | CER top-1 / corr / oracle | improved / worsened | needs_confirm | p50 ms | p95 ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in cmp_out.values():
        for scope in ("overall", "hi/all", "en/all"):
            c = d["cells"].get(scope)
            if c:
                L.append(f"| {d['label']} | {scope} | {c['n']} | {c['top1_wer']:.1f}% | {c['oracle_wer']:.1f}% | {c['corrected_wer']:.1f}% | "
                         f"{_g(c['gap_closed'])} | {c['top1_cer']:.1f} / {c['corrected_cer']:.1f} / {c['oracle_cer']:.1f}% | "
                         f"{c['improved']} / {c['worsened']} | {100 * c['needs_confirm_rate']:.0f}% | {c['latency_p50_ms']:.0f} | {c['latency_p95_ms']:.0f} |")
    L += ["", "### Per language x condition", "",
          "| Lang | Condition | N | top-1 WER | oracle WER | " + " | ".join(d["label"] for d in cmp_out.values()) + " |",
          "|---|---|---|---|---|" + "---|" * len(cmp_out)]
    first = next(iter(cmp_out.values()))["cells"]
    for key in [k for k in first if k != "overall" and not k.endswith("/all")]:
        a = first[key]
        L.append(f"| {key.split('/')[0]} | {key.split('/')[1]} | {a['n']} | {a['top1_wer']:.1f}% | {a['oracle_wer']:.1f}% | " +
                 " | ".join(f"{d['cells'][key]['corrected_wer']:.1f}% ({_g(d['cells'][key]['gap_closed'])}; "
                            f"+{d['cells'][key]['improved']}/-{d['cells'][key]['worsened']}; "
                            f"conf {100 * d['cells'][key]['needs_confirm_rate']:.0f}%)" for d in cmp_out.values()) + " |")
    L += ["", "Cell format: corrected WER (gap closed; +improved/-worsened clips; needs_confirm rate).", "",
          "### Patient-pick mode (top_candidates, k=3)", "",
          "Top-1 accuracy = the corrector's sentence is exactly right after normalisation (WER 0). Top-3 accuracy = any of the 3 candidates "
          "shown to the user is exactly right. `<=1` = at most one word error. ASR = raw top-1 exact rate, for reference.", "",
          "| Corrector | Scope | N | ASR top-1 exact | top-1 acc | top-3 acc | top-1 <=1 word | top-3 <=1 word |", "|---|---|---|---|---|---|---|---|"]
    for d in pp_out.values():
        for key, c in d["cells"].items():
            L.append(f"| {d['label']} | {key} | {c['n']} | {100 * c['asr_top1_acc']:.0f}% | {100 * c['top1_acc']:.0f}% | {100 * c['top3_acc']:.0f}% | "
                     f"{100 * c['top1_le1']:.0f}% | {100 * c['top3_le1']:.0f}% |")
    if recommendation:
        L += ["", f"**Recommendation:** {recommendation}", ""]
    return L


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print(json.dumps(build(), ensure_ascii=False, indent=1))
