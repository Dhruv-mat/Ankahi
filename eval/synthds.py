"""Stress test of M1 n-best + M2 correction on the SYNTHETIC damaged-speech dataset (split == test).

    py -3.11 -m uv run python -m eval.synthds [nbest|correct|all|report]

Resumable: logs/synthds_nbest.jsonl and logs/synthds_corrected.jsonl are keyed by manifest path; re-running
picks up newly generated rows (e.g. Hindi) and skips cached ones. The reference text is only used for scoring;
it never reaches ASR or the corrector. Everything here is SYNTHETIC and never a headline number.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ankahi.asr.metrics import cer, normalize, oracle, wer
from eval import cache_nbest as cn

ROOT = cn.ROOT
SYN = ROOT / "data" / "synthetic"
MANIFEST = SYN / "manifest.csv"
NBEST = ROOT / "logs" / "synthds_nbest.jsonl"
CORR = ROOT / "logs" / "synthds_corrected.jsonl"
LABEL = "SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage)"
LANG_ORDER = ("en", "ta", "hi")
CONDS = ("clean", "whisper", "slurred", "noisy")
SEVS = ("none", "mild", "moderate", "severe")
EPS = 1e-9


def manifest() -> list[dict]:
    rows = [r for r in cn.load_manifest(MANIFEST) if r["split"] == "test" and r["lang"] in LANG_ORDER]
    rows = [r for r in rows if (SYN / r["path"]).exists()]
    rows.sort(key=lambda r: (LANG_ORDER.index(r["lang"]), r["path"]))
    return rows


def run_nbest() -> None:
    import soundfile as sf

    rows = manifest()
    done = cn.load_cache(NBEST)
    todo = [r for r in rows if r["path"] not in done]
    print(f"nbest: {len(rows)} clips, {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    import torch

    from ankahi.asr import transcribe

    for i, r in enumerate(todo):
        audio, sr = sf.read(SYN / r["path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == 16000, (r["path"], sr)
        for attempt in range(cn.OOM_RETRIES):
            try:
                res = transcribe(audio, r["lang"], n_best=cn.N_BEST)
                break
            except Exception as e:  # noqa: BLE001
                if not cn._is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print(f"CUDA OOM {r['path']} (attempt {attempt + 1}); waiting", flush=True)
                time.sleep(cn.OOM_WAIT_S)
        else:
            sys.exit("giving up after repeated CUDA OOM")
        rec = {"path": r["path"], "lang": r["lang"], "sentence_id": r["sentence_id"], "voice": r["voice"],
               "condition": r["condition"], "severity": r["severity"], "reference": r["reference"],
               "hypotheses": [[h.text, h.score, h.rank] for h in res.hypotheses],
               "model_id": res.model_id, "asr_ms": res.timing.ms, "audio_s": round(audio.size / 16000, 3),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with NBEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(f"[{i + 1}/{len(todo)}] {r['path']} {res.timing.ms:.0f} ms", flush=True)


def run_correct() -> None:
    recs = cn.load_cache(NBEST)
    done = cn.load_cache(CORR)
    todo = [r for r in manifest() if r["path"] in recs and r["path"] not in done]
    print(f"correct: {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    from ankahi.correct import correct, warmup
    from ankahi.types import ASRResult, Hypothesis, Timing

    print("ollama warm:", warmup("ollama"), flush=True)
    for i, m in enumerate(todo):
        r = recs[m["path"]]
        asr = ASRResult(lang=r["lang"], hypotheses=[Hypothesis(text=t, score=s, rank=k) for t, s, k in r["hypotheses"]],
                        model_id=r["model_id"], adapter_id=None, timing=Timing(stage="asr", ms=r["asr_ms"]))
        c = correct(asr, history=[], vocab=[], backend="ollama")
        out = {"path": r["path"], "sentence": c.sentence, "confidence": c.confidence, "mode": c.mode,
               "source_rank": c.source_rank, "needs_confirm": c.needs_confirm, "backend": c.backend,
               "correct_ms": c.timing.ms, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with CORR.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(f"[{i + 1}/{len(todo)}] {r['path']} {c.mode} conf={c.confidence:.2f} {c.timing.ms:.0f} ms", flush=True)


# ------------------------------------------------------------------ report


def _pct(x: float | None) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}"


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _corpus(rates: list[float], w: list[int]) -> float:
    s = sum(w)
    return float(np.dot(rates, w) / s) if s else float("nan")


def _clip(r: dict, c: dict) -> dict:
    lang, ref = r["lang"], r["reference"]
    hyps = [h[0] for h in r["hypotheses"]] or [""]
    nref = normalize(ref, lang)
    return {
        "path": r["path"], "lang": lang, "condition": r["condition"], "severity": r["severity"], "ref": ref,
        "top1": hyps[0], "corrected": c["sentence"], "flag": bool(c["needs_confirm"]), "mode": c["mode"],
        "wref": max(len(nref.split()), 1), "cref": max(len(nref), 1),
        "w_top": wer(ref, hyps[0], lang), "c_top": cer(ref, hyps[0], lang),
        "w_or": oracle(hyps, ref, "wer", lang), "c_or": oracle(hyps, ref, "cer", lang),
        "w_cor": wer(ref, c["sentence"], lang), "c_cor": cer(ref, c["sentence"], lang),
    }


def summarise(cl: list[dict]) -> dict:
    W = [c["wref"] for c in cl]
    C = [c["cref"] for c in cl]
    out: dict = {"n": len(cl)}
    for k, key, w in (("top1_wer", "w_top", W), ("oracle_wer", "w_or", W), ("corrected_wer", "w_cor", W),
                      ("top1_cer", "c_top", C), ("oracle_cer", "c_or", C), ("corrected_cer", "c_cor", C)):
        out[k] = _corpus([c[key] for c in cl], w)
    out["improved"] = sum(1 for c in cl if c["w_cor"] < c["w_top"] - EPS)
    out["worsened"] = sum(1 for c in cl if c["w_cor"] > c["w_top"] + EPS)
    out["unchanged"] = len(cl) - out["improved"] - out["worsened"]
    fl = [c for c in cl if c["flag"]]
    nf = [c for c in cl if not c["flag"]]
    out["flagged"] = len(fl)
    out["flag_rate"] = _rate(len(fl), len(cl))
    out["flagged_wrong"] = sum(1 for c in fl if c["w_cor"] > EPS)
    out["confirm_precision"] = _rate(out["flagged_wrong"], len(fl))
    out["unflagged"] = len(nf)
    out["miss_n"] = sum(1 for c in nf if c["w_cor"] > EPS)
    out["miss_rate"] = _rate(out["miss_n"], len(nf))
    out["wrong_corrected"] = sum(1 for c in cl if c["w_cor"] > EPS)
    gap = out["top1_wer"] - out["oracle_wer"]
    out["oracle_gap_wer"] = gap
    out["gap_captured"] = (out["top1_wer"] - out["corrected_wer"]) / gap if gap > 0.005 else None
    return out


_EX_KEYS = ("path", "condition", "severity", "ref", "top1", "corrected", "flag", "w_top", "w_cor")


def build() -> dict:
    rows = manifest()
    nb, co = cn.load_cache(NBEST), cn.load_cache(CORR)
    cl = [_clip(nb[r["path"]], co[r["path"]]) for r in rows if r["path"] in nb and r["path"] in co]
    res: dict = {"label": LABEL, "synthetic": True, "headline": False, "n_clips": len(cl),
                 "n_manifest_test_present": len(rows), "split": "test", "corrector_backend": "ollama",
                 "langs": [lg for lg in LANG_ORDER if any(c["lang"] == lg for c in cl)],
                 "cells": [], "by_condition": [], "by_severity": [], "overall": [], "worst": {}, "worst_regressions": {}}
    for lang in res["langs"]:
        L = [c for c in cl if c["lang"] == lang]
        res["overall"].append({"lang": lang, "subset": "all", **summarise(L)})
        res["overall"].append({"lang": lang, "subset": "degraded only", **summarise([c for c in L if c["condition"] != "clean"])})
        for cond in CONDS:
            for sev in SEVS:
                g = [c for c in L if c["condition"] == cond and c["severity"] == sev]
                if g:
                    res["cells"].append({"lang": lang, "condition": cond, "severity": sev, **summarise(g)})
            g = [c for c in L if c["condition"] == cond]
            if g:
                res["by_condition"].append({"lang": lang, "condition": cond, **summarise(g)})
        for sev in SEVS:
            g = [c for c in L if c["severity"] == sev]
            if g:
                res["by_severity"].append({"lang": lang, "severity": sev, **summarise(g)})
        worst = sorted(L, key=lambda c: (-(c["w_cor"] * c["wref"]), c["path"]))[:5]
        res["worst"][lang] = [{k: c[k] for k in _EX_KEYS} for c in worst]
        worse = sorted([c for c in L if c["w_cor"] > c["w_top"] + EPS], key=lambda c: -((c["w_cor"] - c["w_top"]) * c["wref"]))[:5]
        res["worst_regressions"][lang] = [{k: c[k] for k in _EX_KEYS} for c in worse]
    res["summary"] = {lang: _sentence(lang, res) for lang in res["langs"]}
    return res


def _sentence(lang: str, res: dict) -> str:
    o = next(r for r in res["overall"] if r["lang"] == lang and r["subset"] == "all")
    sev = {r["severity"]: r for r in res["by_severity"] if r["lang"] == lang}
    d = {k: v["top1_wer"] - v["corrected_wer"] for k, v in sev.items()}
    helps = [k for k, v in d.items() if v > 0.005]
    hurts = [k for k, v in d.items() if v < -0.005]

    def fmt(ks: list[str]) -> str:
        return ", ".join(f"{k} ({_pct(sev[k]['top1_wer'])}->{_pct(sev[k]['corrected_wer'])}%)" for k in ks)

    s = (f"**{lang}**: corrected WER {_pct(o['corrected_wer'])}% vs top-1 {_pct(o['top1_wer'])}% vs best-of-5 {_pct(o['oracle_wer'])}% "
         f"(N={o['n']}; {o['improved']} clips improved, {o['worsened']} worsened, {o['unchanged']} unchanged). ")
    s += f"Correction helps at severity {fmt(helps)}. " if helps else "Correction does not help at any severity level. "
    s += f"It hurts at {fmt(hurts)}. " if hurts else ""
    s += (f"Confirm flag: {o['flagged']}/{o['n']} clips flagged, {_pct(o['confirm_precision'])}% of flagged were wrong (precision), "
          f"but {o['miss_n']}/{o['unflagged']} unflagged outputs ({_pct(o['miss_rate'])}%) were wrong (miss rate); only "
          f"{_pct(_rate(o['flagged_wrong'], o['wrong_corrected']))}% of all wrong outputs were flagged. ")
    gc = o["gap_captured"]
    s += (f"Oracle gap {100 * o['oracle_gap_wer']:.1f} pts; the corrector captures {100 * gc:.0f}% of it." if gc is not None
          else f"Oracle gap {100 * o['oracle_gap_wer']:.1f} pts (too small to compute a capture share).")
    return s


def _tbl(rows: list[dict], first: list[tuple[str, str]]) -> list[str]:
    head = [h for h, _ in first] + ["N", "top-1 WER", "best-of-5 WER", "corr. WER", "top-1 CER", "best-of-5 CER", "corr. CER",
                                    "impr/wors/same", "flagged", "confirm prec.", "miss rate"]
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        f = [str(r.get(k, "")) for _, k in first]
        cp = _pct(r["confirm_precision"]) + (f" ({r['flagged_wrong']}/{r['flagged']})" if r["flagged"] else "")
        mr = _pct(r["miss_rate"]) + (f" ({r['miss_n']}/{r['unflagged']})" if r["unflagged"] else "")
        L.append("| " + " | ".join(f + [str(r["n"]), _pct(r["top1_wer"]), _pct(r["oracle_wer"]), _pct(r["corrected_wer"]),
                                       _pct(r["top1_cer"]), _pct(r["oracle_cer"]), _pct(r["corrected_cer"]),
                                       f"{r['improved']}/{r['worsened']}/{r['unchanged']}",
                                       f"{r['flagged']} ({_pct(r['flag_rate'])}%)", cp, mr]) + " |")
    return L


def _cell(t: str) -> str:
    return t.replace("|", "/").replace("\n", " ")


def _examples(ws: list[dict]) -> list[str]:
    L = ["| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |", "|---|---|---|---|---|---|"]
    for w in ws:
        L.append(f"| {w['condition']}/{w['severity']} `{Path(w['path']).name}` | {_cell(w['ref'])} | {_cell(w['top1'])} | "
                 f"{_cell(w['corrected'])} | {'yes' if w['flag'] else 'NO'} | {_pct(w['w_top'])} / {_pct(w['w_cor'])} |")
    return L + [""]


def section(res: dict) -> list[str]:
    L = ["## Synthetic stress test (M2 at scale)", "",
         f"> **{LABEL}. Never a headline number.** Test split only ({res['n_clips']} clips scored; languages: "
         f"{', '.join(res['langs'])}). Audio is TTS speech with signal-processing damage, not people with impaired speech.",
         "> Pipeline: guarded `transcribe(n_best=5)` then `correct(history=[], vocab=[], backend=\"ollama\")`. The reference text is "
         "used only for scoring (never in ASR or the corrector). WER/CER are corpus-level (weighted by reference words/chars), "
         "normalisation as elsewhere in this file. best-of-5 = oracle n-best. impr/wors/same = per-clip WER of corrected vs top-1. "
         "confirm prec. = share of flagged (needs_confirm) clips whose corrected output is actually wrong (WER > 0); "
         "miss rate = share of unflagged clips whose corrected output is wrong. Cells are small (N shown); "
         "treat differences of a few points as noise.",
         ""]
    if "hi" not in res["langs"]:
        L += ["> Hindi is **not** included in this run: its synthetic clips were still being generated. Re-running "
              "`py -3.11 -m eval.synthds` picks up new Hindi rows and skips cached ones.", ""]
    if "ta" in res["langs"]:
        L += ["> **Tamil:** this is Tamil's only accuracy coverage in this project (no real Tamil recordings exist), and it is "
              "synthetic. Treat it as a pipeline sanity check, not a measure of Tamil users' experience.", ""]
    L += [f"### Summary per language ({LABEL})", ""] + [f"- {s}" for s in res["summary"].values()]
    L += ["", f"### Overall per language ({LABEL})", ""] + _tbl(res["overall"], [("Lang", "lang"), ("Subset", "subset")])
    L += ["", f"### By language x severity, all conditions; clean = none ({LABEL})", ""]
    L += _tbl(res["by_severity"], [("Lang", "lang"), ("Severity", "severity")])
    L += ["", f"### By language x condition ({LABEL})", ""] + _tbl(res["by_condition"], [("Lang", "lang"), ("Condition", "condition")])
    L += ["", f"### By language x condition x severity ({LABEL})", ""]
    L += _tbl(res["cells"], [("Lang", "lang"), ("Condition", "condition"), ("Severity", "severity")])
    L += ["", f"### Five worst examples per language: most word errors left after correction ({LABEL})", ""]
    for lang, ws in res["worst"].items():
        L += [f"**{lang}**", ""] + _examples(ws)
    L += [f"### Worst regressions: corrected worse than top-1 ({LABEL})", ""]
    for lang, ws in res["worst_regressions"].items():
        L += ([f"**{lang}**", ""] + _examples(ws)) if ws else [f"**{lang}**: none.", ""]
    return L


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("nbest", "all"):
        run_nbest()
    if which in ("correct", "all"):
        run_correct()
    if which == "report":
        print("\n".join(section(build())))


if __name__ == "__main__":
    main()
