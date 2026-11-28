"""Paired top-1 vs LLM-corrected analysis on the synthetic set -> logs/corr_paired.json.

    py -3.11 -m uv run python -m eval.corr_paired

Per (lang, condition): clips where correction lowered / raised / left unchanged the per-clip
WER, corpus WER top-1 vs corrected, mode counts, and WER on the clips the system would speak
WITHOUT asking for confirmation (needs_confirm = False). Simulated clips (FLEURS + signal
processing degradation), N=25 per cell. Reads only the caches; no models are run.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from ankahi.asr.metrics import normalize

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return [json.loads(x) for x in (ROOT / p).read_text(encoding="utf-8").splitlines() if x.strip()]


def edits(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not h:
        return len(r.split()), len(r.split())
    po = jiwer.process_words(r, h)
    return po.substitutions + po.deletions + po.insertions, len(r.split())


def main() -> None:
    nb = {r["path"]: r for r in load("logs/synth_nbest.jsonl")}
    co = {r["path"]: r for r in load("logs/synth_corrected.jsonl")}
    cells = defaultdict(list)
    for p, r in nb.items():
        if p in co:
            cells[(r["lang"], r["condition"])].append((r, co[p]))
    out = []
    for (lang, cond), rows in sorted(cells.items()):
        better = worse = same = 0
        e1 = e2 = nref = eg = ng = 0
        confirm = 0
        modes = Counter()
        worse_ex = []
        for r, c in rows:
            a, n = edits(r["reference"], r["hypotheses"][0][0], lang)
            b, _ = edits(r["reference"], c["sentence"], lang)
            e1, e2, nref = e1 + a, e2 + b, nref + n
            better += b < a
            worse += b > a
            same += b == a
            modes[c["mode"]] += 1
            confirm += bool(c["needs_confirm"])
            if not c["needs_confirm"]:
                eg += b
                ng += n
            if b > a and len(worse_ex) < 2:
                worse_ex.append({"ref": r["reference"][:90], "top1": r["hypotheses"][0][0][:90], "corrected": c["sentence"][:90], "mode": c["mode"]})
        out.append({
            "lang": lang, "condition": cond, "n": len(rows), "ref_words": nref,
            "top1_wer": round(e1 / nref, 4), "corrected_wer": round(e2 / nref, 4),
            "improved": better, "worsened": worse, "unchanged": same,
            "modes": dict(modes), "needs_confirm": confirm,
            "corrected_wer_on_unconfirmed": round(eg / ng, 4) if ng else None, "n_unconfirmed_words": ng,
            "worse_examples": worse_ex,
        })
    tot = {"improved": sum(o["improved"] for o in out), "worsened": sum(o["worsened"] for o in out),
           "unchanged": sum(o["unchanged"] for o in out), "n": sum(o["n"] for o in out)}
    (ROOT / "logs" / "corr_paired.json").write_text(json.dumps({"total": tot, "cells": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(tot)
    for o in out:
        print(o["lang"], o["condition"], o["n"], "top1", o["top1_wer"], "corr", o["corrected_wer"], "+", o["improved"], "-", o["worsened"], "=", o["unchanged"],
              o["modes"], "confirm", o["needs_confirm"], "unconf_wer", o["corrected_wer_on_unconfirmed"])


if __name__ == "__main__":
    main()
