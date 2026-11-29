"""Offline skip/confirm analysis on the cached real n-best + cached always-LLM (Ollama) outputs.

    py -3.11 -m uv run python -m ankahi.correct.tune

Inputs: logs/real_nbest.jsonl (ASR n-best + asr_ms), logs/corr_cmp_ollama.jsonl (always-LLM output,
correct_ms, needs_confirm under the OLD rule). No LLM is called. Writes logs/correct_tune.json.
"""

from __future__ import annotations

import itertools
import json
import random
import statistics

from ankahi.asr.metrics import normalize, wer
from ankahi.config import ROOT
from ankahi.correct.prompt import hypothesis_weights
from ankahi.correct.scoring import AGREE_SCALE, agreement
from ankahi.types import ASRResult, Hypothesis, Timing


def load():
    nb = [json.loads(l) for l in (ROOT / "logs/real_nbest.jsonl").open(encoding="utf-8")]
    cm = {r["path"]: r for r in map(json.loads, (ROOT / "logs/corr_cmp_ollama.jsonl").open(encoding="utf-8"))}
    rows = []
    for r in nb:
        asr = ASRResult(lang=r["lang"], model_id=r["model_id"], timing=Timing(stage="asr", ms=r["asr_ms"]),
                        hypotheses=[Hypothesis(text=t, score=s, rank=k) for t, s, k in r["hypotheses"]])
        c = cm[r["path"]]
        top = asr.hypotheses[0]
        rows.append(dict(
            lang=r["lang"], ref=r["reference"], asr_ms=r["asr_ms"], top=top.text.strip(), top_score=top.score,
            n=len(asr.hypotheses), agree=agreement(top.text, asr), llm=c["sentence"], llm_ms=c["correct_ms"],
            llm_confirm=c["needs_confirm"], llm_agree=agreement(c["sentence"], asr),
            llm_edited=normalize(c["sentence"], r["lang"]) != normalize(top.text, r["lang"]),
        ))
    return rows


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def wrong(r, out):
    return normalize(out, r["lang"]) != normalize(r["ref"], r["lang"])


def mean_wer(rows, outs):
    return statistics.mean(wer(r["ref"], o, r["lang"]) for r, o in zip(rows, outs))


def skip(r, tau, floor):
    return r["agree"] >= tau and r["top_score"] >= floor


def flag_new(r, skipped, tc, flag_edit, floor_asr=-2.3):
    out = r["top"] if skipped else r["llm"]
    ag = r["agree"] if skipped else r["llm_agree"]
    s = r["top_score"] if skipped else max(r["top_score"], r["top_score"])
    return ag < tc or s < floor_asr or (flag_edit and not skipped and r["llm_edited"])


def catch_ff(rows, flags, outs):
    w = [wrong(r, o) for r, o in zip(rows, outs)]
    nw, nc = sum(w), len(w) - sum(w)
    catch = sum(f and x for f, x in zip(flags, w)) / max(1, nw)
    ff = sum(f and not x for f, x in zip(flags, w)) / max(1, nc)
    return catch, ff, nw, nc


def pick_tc(rows, tau, floor, flag_edit, cap=0.15):
    best = None
    for tc in [i / 20 for i in range(0, 21)]:
        sk = [skip(r, tau, floor) for r in rows]
        outs = [r["top"] if s else r["llm"] for r, s in zip(rows, sk)]
        fl = [flag_new(r, s, tc, flag_edit) for r, s in zip(rows, sk)]
        c, f, *_ = catch_ff(rows, fl, outs)
        if f <= cap and (best is None or (c, tc) > (best[0], best[1])):
            best = (c, tc)
    return best[1] if best else 0.0


def cv(rows, tau, floor, flag_edit, folds, seed=0):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    parts = [idx[i::folds] for i in range(folds)]
    flags, outs = [None] * len(rows), [None] * len(rows)
    chosen = []
    for p in parts:
        tr = [rows[i] for i in idx if i not in set(p)]
        tc = pick_tc(tr, tau, floor, flag_edit)
        chosen.append(tc)
        for i in p:
            s = skip(rows[i], tau, floor)
            outs[i] = rows[i]["top"] if s else rows[i]["llm"]
            flags[i] = flag_new(rows[i], s, tc, flag_edit)
    return catch_ff(rows, flags, outs), chosen


def main():
    rows = load()
    res = {"n": len(rows)}
    # baseline
    out_top = [r["top"] for r in rows]
    out_llm = [r["llm"] for r in rows]
    res["wer_top1"] = mean_wer(rows, out_top)
    res["wer_llm"] = mean_wer(rows, out_llm)
    c, f, nw, nc = catch_ff(rows, [r["llm_confirm"] for r in rows], out_llm)
    res["old_rule"] = dict(catch=c, false_flag=f, wrong=nw, correct=nc)
    for lang in ("en", "hi"):
        sub = [r for r in rows if r["lang"] == lang]
        res[f"wer_{lang}"] = dict(top1=mean_wer(sub, [r["top"] for r in sub]), llm=mean_wer(sub, [r["llm"] for r in sub]))
    grid = []
    for tau, floor in itertools.product([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98], [-1.0, -0.7, -0.5, -0.3, -0.2]):
        sk = [skip(r, tau, floor) for r in rows]
        outs = [r["top"] if s else r["llm"] for r, s in zip(rows, sk)]
        grid.append(dict(tau=tau, floor=floor, skip=sum(sk) / len(rows), wer=mean_wer(rows, outs),
                         n_wrong=sum(wrong(r, o) for r, o in zip(rows, outs))))
    res["grid"] = grid
    TAU, FLOOR = 0.85, -0.5  # chosen from the grid: max skip rate with no WER loss vs always-LLM
    sk = [skip(r, TAU, FLOOR) for r in rows]
    res["policy"] = dict(tau=TAU, floor=FLOOR, skip_rate=sum(sk) / len(rows))
    outs = [r["top"] if s else r["llm"] for r, s in zip(rows, sk)]
    res["wer_policy"] = mean_wer(rows, outs)
    lat = {}
    for lang in ("en", "hi", "all"):
        sel = [(r, s) for r, s in zip(rows, sk) if lang == "all" or r["lang"] == lang]
        cm = lambda r, s: 0.0 if s else r["llm_ms"]
        e2e_before = [r["asr_ms"] + r["llm_ms"] for r, s in sel]
        e2e_after = [r["asr_ms"] + cm(r, s) for r, s in sel]
        lat[lang] = dict(n=len(sel), skip=sum(s for _, s in sel) / len(sel),
                         corr_p50_before=pct([r["llm_ms"] for r, _ in sel], .5), corr_p95_before=pct([r["llm_ms"] for r, _ in sel], .95),
                         corr_p50_after=pct([cm(r, s) for r, s in sel], .5), corr_p95_after=pct([cm(r, s) for r, s in sel], .95),
                         asr_p50=pct([r["asr_ms"] for r, _ in sel], .5), asr_p95=pct([r["asr_ms"] for r, _ in sel], .95),
                         e2e_p50_before=pct(e2e_before, .5), e2e_p95_before=pct(e2e_before, .95),
                         e2e_p50_after=pct(e2e_after, .5), e2e_p95_after=pct(e2e_after, .95),
                         over3s_after=sum(x > 3000 for x in e2e_after), over3s_before=sum(x > 3000 for x in e2e_before))
    res["latency"] = lat
    cvres = {}
    for fe in (False, True):
        for name, folds in (("loo", len(rows)), ("5fold", 5)):
            runs = [cv(rows, TAU, FLOOR, fe, folds, seed) for seed in (range(10) if folds == 5 else [0])]
            cvres[f"flag_edit={fe},{name}"] = dict(
                catch=statistics.mean(r[0][0] for r in runs), false_flag=statistics.mean(r[0][1] for r in runs),
                chosen_tc=sorted(set(t for r in runs for t in r[1])))
    res["cv"] = cvres
    # also: skip disabled (always-LLM) with the same confirm rule, to separate the effects
    full_tc = {fe: pick_tc(rows, TAU, FLOOR, fe) for fe in (False, True)}
    res["tc_fit_all"] = full_tc
    json.dump(res, open(ROOT / "logs/correct_tune.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
