"""Overnight personal-LoRA accuracy push (29-30 Nov): augmentation, hyper-parameter sweep, multi-seed + exact weight
averaging, all scored with the SAME 5-fold CV as v1 (eval/cv_personal.py, eval/cv_folds.json).

    py -3.11 -m uv run python eval/cv_sweep.py            # detached; hard stop at --stop (default 10:45 next morning)

Stages per language (greedy coordinate search; selection = pooled out-of-fold top-1 WER strict, ties keep the earlier):
  hi: init (VAANI_HI = v1 vs VAANI_HI_XL) -> +augment -> lr x0.5 / x2 -> from-base branch (rank 8/16/32, layers 6/12/24;
      rank/layers cannot change when continuing from a stage-1 adapter) -> 3 seeds + exact average of the best.
  en: +augment -> rank 8/32 -> lr x0.5 / x2 -> layers 8/32 -> 3 seeds + exact average.
The sweep uses the take list frozen at start; the final phase re-reads the manifest, so Personalise takes recorded
during the night are included there (v1 is re-scored on the same takes and folds).
Selecting on the same CV that is reported is optimistic (no nested CV at n~35): the report says so, and promotion needs
the paired sentence-bootstrap 95 % CI of (candidate - v1) top-1 WER strict to exclude 0.
Writes logs/cv_sweep.json (after every config) and docs/asr-sweep.md (at the end). Real takes only; no cloud calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ANKAHI_CLOUD_RETRY"] = "0"

import eval.cv_personal as cv  # noqa: E402

OUT_JSON = ROOT / "logs" / "cv_sweep.json"
OUT_MD = ROOT / "docs" / "asr-sweep.md"
REF = {"hi": "hi_vaani_personal", "en": "en_personal"}
M = "wer_strict"


def cfg_name(lang: str, phase: str, label: str) -> str:
    # language in the name so hi/en configs with the same label never share adapter dirs or result keys
    # (hi keeps the original names so its cached fold adapters stay valid)
    return f"sw_{phase}_{label}" if lang == "hi" else f"sw_{phase}_{lang}_{label}"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} SWEEP {msg}"
    print(line, flush=True)
    with (ROOT / "logs" / "lora_progress.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class Sweep:
    def __init__(self, stop: datetime, sweep_until: datetime, seeds_until: datetime):
        self.stop, self.sweep_until, self.seeds_until = stop, sweep_until, seeds_until
        self.results: dict = {"started": datetime.now().isoformat(timespec="seconds"), "configs": {}, "phases": {}}
        self.n = 0

    def save(self) -> None:
        OUT_JSON.write_text(json.dumps(self.results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def score(self, lang: str, label: str, spec: dict | None, phase: str, ref_cfg: str = "v1") -> dict | None:
        """Run one candidate row next to the v1 reference row (cached) and return its metrics + paired deltas."""
        name = cfg_name(lang, phase, label)
        rows = {REF[lang]: dict(cv.CONFIGS["v1"]["rows"][REF[lang]], reuse=ref_cfg)}
        if spec is not None:
            rows["cand"] = spec
        cv.CONFIGS[name] = {"description": f"sweep {phase} {lang} {label}", "rows": rows,
                            "pairs": [("cand", REF[lang])] if spec is not None else []}
        t0 = time.time()
        log(f"START {name}: {json.dumps({k: v for k, v in (spec or {}).items() if k not in ('base',)}, default=str)}")
        try:
            out = cv.run(SimpleNamespace(config=name, langs=lang, folds_only=False, report_only=False, retrain=False,
                                         base_compare=False, sarvam_calls=0, no_write=True))
        except Exception as e:  # one failed config must not kill the night
            log(f"CRASH {name}: {e!r}")
            (ROOT / "logs" / "cv_sweep_errors.log").open("a", encoding="utf-8").write(f"=== {name}\n{traceback.format_exc()}\n")
            return None
        d = out["langs"][lang]
        rec = {"lang": lang, "label": label, "phase": phase, "spec": spec, "n_takes": d["n_takes"], "n_sentences": d["n_sentences"],
               "minutes": round((time.time() - t0) / 60, 1), "folds_sha256": out["folds_sha256"],
               "base": {k: d["rows"]["base"][k] for k in cv.KINDS}, "v1": {k: d["rows"][REF[lang]][k] for k in cv.KINDS}}
        if spec is not None:
            rec["cand"] = {k: d["rows"]["cand"][k] for k in cv.KINDS}
            rec["cand_top1_ci95"] = d["rows"]["cand"]["top1_ci95"]
            p = d["paired"][f"cand - {REF[lang]}"]
            rec["vs_v1"] = {k: {"delta": p[k]["delta"], "ci95": p[k]["ci95"]} for k in cv.KINDS}
            rec["vs_v1"]["ci_excludes_zero_top1"] = p["ci_excludes_zero_top1"]
            rec["vs_v1"]["ci_excludes_zero_best3"] = p["ci_excludes_zero_best3"]
            rec["vs_v1"]["clips_better_worse_same_wer_strict"] = p["clips_better_worse_same"]["wer_strict"]
            log(f"DONE {name}: top1 {rec['cand']['top1'][M]:.4f} best3 {rec['cand']['best3'][M]:.4f} "
                f"(v1 {rec['v1']['top1'][M]:.4f}/{rec['v1']['best3'][M]:.4f}) "
                f"delta {p['top1']['delta'][M]:+.4f} CI {p['top1']['ci95'][M]} {rec['minutes']} min")
        else:
            log(f"DONE {name}: v1 top1 {rec['v1']['top1'][M]:.4f} best3 {rec['v1']['best3'][M]:.4f}")
        self.results["configs"][name] = rec
        self.save()
        return rec


def wer(rec: dict | None, kind: str = "top1") -> float:
    if rec is None:
        return 9.9
    return rec["cand" if "cand" in rec else "v1"][kind][M]


def spec_of(rec: dict, lang: str) -> dict:
    return dict(rec["spec"]) if rec.get("spec") else dict(cv.CONFIGS["v1"]["rows"][REF[lang]])


def config_name(rec: dict) -> str:
    return cfg_name(rec["lang"], rec["phase"], rec["label"])


def staged(sw: Sweep, lang: str) -> tuple[dict, dict]:
    """Greedy search; returns (best spec, best record)."""
    v1spec = dict(cv.CONFIGS["v1"]["rows"][REF[lang]])
    ref = sw.score(lang, "v1", None, "ref")
    best_spec, best = v1spec, ref

    def consider(label: str, spec: dict) -> None:
        nonlocal best_spec, best
        if datetime.now() > sw.sweep_until:
            log(f"SKIP {lang} {label}: past sweep deadline {sw.sweep_until:%H:%M}")
            return
        r = sw.score(lang, label, spec, "sweep")
        if r is not None and (wer(r), wer(r, "best3")) < (wer(best), wer(best, "best3")):
            best_spec, best = spec, r
            log(f"BEST {lang} <- {label} ({wer(r):.4f})")

    def aug(spec: dict) -> dict:
        return dict(spec, augment=True, eval_every=spec["eval_every"] * 3)  # 3x utterances: keep evals per epoch equal

    if lang == "hi":
        xl = dict(v1spec, init=str(ROOT / "data" / "adapters" / "VAANI_HI_XL"))
        consider("xl", xl)
        consider("aug", aug(best_spec))
        for f, lab in ((0.5, "lr_half"), (2.0, "lr_x2")):
            consider(lab, dict(best_spec, lr=best_spec["lr"] * f))
        # from-base branch: rank / layers only matter without a stage-1 init
        fresh = dict(cv.CONFIGS["v1"]["rows"]["hi_personal"])
        if best_spec.get("augment"):
            fresh = aug(fresh)
        fr_best, fr_w = None, 9.9
        for r in (8, 16, 32):
            consider(f"fresh_r{r}", dict(fresh, rank=r))
            rec = sw.results["configs"].get(cfg_name(lang, "sweep", f"fresh_r{r}"))
            if rec and wer(rec) < fr_w:
                fr_best, fr_w = dict(fresh, rank=r), wer(rec)
        if fr_best is not None:
            for L in (6, 24):
                consider(f"fresh_r{fr_best['rank']}_L{L}", dict(fr_best, encoder_layers=L))
    else:
        consider("aug", aug(best_spec))
        for r in (8, 32):
            consider(f"r{r}", dict(best_spec, rank=r))
        for f, lab in ((0.5, "lr_half"), (2.0, "lr_x2")):
            consider(lab, dict(best_spec, lr=best_spec["lr"] * f))
        for L in (8, 32):
            consider(f"L{L}", dict(best_spec, encoder_layers=L))
    return best_spec, best


def seeds_and_average(sw: Sweep, lang: str, spec: dict, phase: str, best_rec: dict | None = None) -> dict:
    """Seeds 1234, 1, 2 of `spec`, then the exact average; returns {label: record}. In the seeds phase seed 1234 is the
    sweep's own run of the winning config (same takes, same seed), so its fold adapters are reused, not retrained."""
    out = {}
    base_spec = {k: v for k, v in spec.items() if k != "reuse"}
    seed_rows = []
    for sd in (1234, 1, 2):
        if phase == "seeds" and sd == base_spec.get("seed") and best_rec is not None:
            if "cand" in best_rec:
                seed_rows.append((config_name(best_rec), "cand"))
            else:  # v1 recipe won: its fold adapters live in the v1 config
                seed_rows.append(("v1", REF[lang]))
            out[f"{lang}_seed{sd}"] = best_rec
            continue
        if datetime.now() > (sw.seeds_until if phase == "seeds" else sw.stop - timedelta(minutes=40)):
            log(f"SKIP {lang} seed {sd}: past deadline")
            return out
        s = dict(base_spec, seed=sd)
        label = f"{lang}_seed{sd}"
        out[label] = sw.score(lang, label, s, phase)
        seed_rows.append((cfg_name(lang, phase, label), "cand"))
    avg = {"lang": lang, "base": base_spec["base"], "average_of": seed_rows, "seed_specs": "see seeds"}
    out[f"{lang}_avg3"] = sw.score(lang, f"{lang}_avg3", avg, phase)
    return out


def write_md(sw: Sweep) -> None:
    R = sw.results
    L = ["# Overnight accuracy push: augmentation, sweep, multi-seed + averaging (5-fold CV vs v1)", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by `eval/cv_sweep.py`. Real Personalise takes only (acted mumbling by "
         "the user), same sentence-disjoint folds as v1 (`eval/cv_folds.json`), guarded decoder, n-best 5. "
         "WER strict pooled over out-of-fold takes; best-of-3 = oracle over the top 3 hypotheses (what patient-pick shows). "
         "CI = paired sentence bootstrap (10k) of candidate minus v1. **Selection used the same CV, so the best numbers are "
         "optimistic**; promotion requires the top-1 CI to exclude 0.", ""]
    for ph in ("sweep", "seeds", "final"):
        recs = [r for r in R["configs"].values() if r["phase"] == ph and "cand" in r]
        if not recs:
            continue
        L += [f"## Phase: {ph}", "", "| lang | config | N takes | top-1 WER | best-of-3 WER | Δ top-1 vs v1 [95 % CI] | Δ best-of-3 vs v1 [95 % CI] | v1 top-1 / best-of-3 |",
              "|---|---|---|---|---|---|---|---|"]
        for r in recs:
            v = r["vs_v1"]
            L.append(f"| {r['lang']} | {r['label']} | {r['n_takes']} | {100 * r['cand']['top1'][M]:.1f} % | {100 * r['cand']['best3'][M]:.1f} % | "
                     f"{100 * v['top1']['delta'][M]:+.1f} [{100 * v['top1']['ci95'][M][0]:+.1f}, {100 * v['top1']['ci95'][M][1]:+.1f}] | "
                     f"{100 * v['best3']['delta'][M]:+.1f} [{100 * v['best3']['ci95'][M][0]:+.1f}, {100 * v['best3']['ci95'][M][1]:+.1f}] | "
                     f"{100 * r['v1']['top1'][M]:.1f} / {100 * r['v1']['best3'][M]:.1f} % |")
        L.append("")
    rec = R.get("recommendation", {})
    if rec:
        L += ["## Recommendation", ""] + [f"- **{k}**: {v}" for k, v in rec.items()] + [""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    tomorrow = (datetime.now() + timedelta(days=1)).date()
    ap.add_argument("--stop", default=f"{tomorrow} 10:45")
    ap.add_argument("--sweep-until", default=f"{tomorrow} 05:30")
    ap.add_argument("--seeds-until", default=f"{tomorrow} 07:30")
    ap.add_argument("--langs", default="hi,en")
    a = ap.parse_args()
    fmt = "%Y-%m-%d %H:%M"
    sw = Sweep(datetime.strptime(a.stop, fmt), datetime.strptime(a.sweep_until, fmt), datetime.strptime(a.seeds_until, fmt))
    langs = a.langs.split(",")

    # freeze the take list for the sweep
    takes0 = cv.load_takes()
    cv.TAKES_ONLY = set(takes0["path"])
    sw.results["sweep_takes"] = {l: int((takes0["lang"] == l).sum()) for l in langs}
    log(f"start: frozen takes {sw.results['sweep_takes']}; stop {a.stop}")

    best = {}
    for lang in langs:
        best[lang] = staged(sw, lang)
        sw.results["phases"][f"best_{lang}"] = {"spec": best[lang][0], "top1": wer(best[lang][1]), "best3": wer(best[lang][1], "best3")}
        sw.save()
    for lang in langs:
        seeds_and_average(sw, lang, best[lang][0], "seeds", best[lang][1])
        sw.save()

    # final phase: include takes recorded tonight
    cv.TAKES_ONLY = None
    takes1 = cv.load_takes()
    now_n = {l: int((takes1["lang"] == l).sum()) for l in langs}
    sw.results["final_takes"] = now_n
    if now_n != sw.results["sweep_takes"] and datetime.now() < sw.stop - timedelta(minutes=60):
        log(f"final phase with new takes {sw.results['sweep_takes']} -> {now_n}")
        for lang in langs:
            if now_n[lang] == sw.results["sweep_takes"][lang]:
                continue
            sw.score(lang, "v1", None, "final")
            # winner of the seeds phase (single best seed or the average) re-scored on all takes
            seeds = {k: v for k, v in sw.results["configs"].items() if v["phase"] == "seeds" and v["lang"] == lang and "cand" in v}
            if seeds:
                seeds_and_average(sw, lang, best[lang][0], "final")
    else:
        log(f"final phase: no new takes ({now_n}) or no time; sweep/seeds results are final")

    # recommendation
    recd = {}
    for lang in langs:
        cands = [r for r in sw.results["configs"].values() if r["lang"] == lang and "cand" in r]
        ph = "final" if any(r["phase"] == "final" for r in cands) else None
        pool = [r for r in cands if r["phase"] == ph] if ph else [r for r in cands if r["phase"] in ("sweep", "seeds")]
        if not pool:
            recd[lang] = "no candidate finished; keep v1"
            continue
        b = min(pool, key=lambda r: (r["cand"]["top1"][M], r["cand"]["best3"][M]))
        v = b["vs_v1"]
        ok = v["top1"]["delta"][M] < 0 and v["ci_excludes_zero_top1"][M]
        recd[lang] = (f"best = {b['phase']}/{b['label']}: top-1 {100 * b['cand']['top1'][M]:.1f} % vs v1 {100 * b['v1']['top1'][M]:.1f} % "
                      f"(Δ {100 * v['top1']['delta'][M]:+.1f}, CI [{100 * v['top1']['ci95'][M][0]:+.1f}, {100 * v['top1']['ci95'][M][1]:+.1f}]); "
                      f"best-of-3 {100 * b['cand']['best3'][M]:.1f} % vs {100 * b['v1']['best3'][M]:.1f} %. "
                      + ("PROMOTE (CI excludes 0)" if ok else "keep v1 (not reliably better)"))
        sw.results.setdefault("promote", {})[lang] = {"ok": ok, "config": config_name(b), "spec": b["spec"]}
    sw.results["recommendation"] = recd
    sw.results["finished"] = datetime.now().isoformat(timespec="seconds")
    sw.save()
    write_md(sw)
    log(f"FINISHED: {json.dumps(recd, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
