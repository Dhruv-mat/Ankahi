"""Compare pre-penalty (logs/pre_penalty) vs post-penalty real-clip caches. Writes logs/postpenalty_real.json."""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
from ankahi.asr.metrics import wer, cer, oracle
from eval import cache_nbest as cn
R = Path(__file__).resolve().parents[1] / "logs"
def agg(nb, co):
    cells = defaultdict(lambda: defaultdict(float)); out = {}
    for p, r in nb.items():
        ref = r["reference"]; hy = [h[0] for h in r["hypotheses"]]
        c = co[p]; k = (r["lang"], r["condition"])
        cells[k]["n"] += 1; cells[k]["confirm"] += bool(c["needs_confirm"])
        cells[k]["top1"] += wer(ref, hy[0]); cells[k]["corr"] += wer(ref, c["sentence"])
        cells[k]["conf_when_wrong"] += bool(c["needs_confirm"]) and wer(ref, c["sentence"]) > 0
        cells[k]["wrong"] += wer(ref, c["sentence"]) > 0
    return cells
old_nb, new_nb = cn.load_cache(R/"pre_penalty"/"real_nbest.jsonl"), cn.load_cache(R/"real_nbest.jsonl")
old_co, new_co = cn.load_cache(R/"pre_penalty"/"real_corrected.jsonl"), cn.load_cache(R/"real_corrected.jsonl")
res = {"changed_hyps": [], "changed_corrected": [], "cells": {}}
for p in new_nb:
    o, n = old_nb[p], new_nb[p]
    ot, nt = [h[0] for h in o["hypotheses"]], [h[0] for h in n["hypotheses"]]
    oscr, nscr = [h[1] for h in o["hypotheses"]], [h[1] for h in n["hypotheses"]]
    if ot != nt or any(abs(a-b) > 1e-6 for a, b in zip(oscr, nscr)):
        res["changed_hyps"].append({"path": p, "top1_changed": ot[0] != nt[0], "order_changed": ot != nt,
            "old_scores": oscr, "new_scores": nscr, "ref": n["reference"], "old_top1": ot[0][:80], "new_top1": nt[0][:80]})
    if old_co[p]["sentence"] != new_co[p]["sentence"] or old_co[p]["needs_confirm"] != new_co[p]["needs_confirm"]:
        res["changed_corrected"].append({"path": p, "old": [old_co[p]["sentence"], old_co[p]["needs_confirm"], old_co[p]["confidence"]],
            "new": [new_co[p]["sentence"], new_co[p]["needs_confirm"], new_co[p]["confidence"]]})
for tag, nb, co in (("old", old_nb, old_co), ("new", new_nb, new_co)):
    for k, v in agg(nb, co).items():
        res["cells"].setdefault(f"{k[0]}/{k[1]}", {})[tag] = dict(v)
(R/"postpenalty_real.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("changed hyps:", len(res["changed_hyps"]), "top1 changed:", sum(x["top1_changed"] for x in res["changed_hyps"]), "corrected changed:", len(res["changed_corrected"]))
for x in res["changed_hyps"]: print(" H", x["path"], x["top1_changed"], x["order_changed"], [round(s,2) for s in x["old_scores"][:3]], [round(s,2) for s in x["new_scores"][:3]])
for x in res["changed_corrected"]: print(" C", x["path"], x["old"][1:], "->", x["new"][1:], "| sentence same" if x["old"][0]==x["new"][0] else "| sentence CHANGED")
for k, v in sorted(res["cells"].items()):
    print(k, {t: (int(d["n"]), int(d["confirm"]), round(100*d["corr"]/d["n"],1), round(100*d["top1"]/d["n"],1), int(d["wrong"]), int(d["conf_when_wrong"])) for t, d in v.items()})
