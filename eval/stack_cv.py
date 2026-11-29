"""Item 2 (30 Nov overnight): stack the TORGO-dysarthric stage-1 adapter under the user's personal adapter (v3 candidate)
and apply the promotion rule.

    py -3.11 -m uv run python eval/stack_cv.py cv          # 5-fold CV of the stacked recipe (3 seeds + exact average)
    py -3.11 -m uv run python eval/stack_cv.py gates       # if CV passes: production adapters, held-out + normal-speech checks

Stacks (personal stage = the v2 recipe: --augment, lr 2e-4, 3 seeds, exact LoRA-delta average):
  hi: IndicWhisper -> VAANI_HI_XL -> TORGO_DYS_HI_ALL -> personal      en: turbo -> TORGO_DYS_EN_ALL -> personal
PROMOTION RULE (per language, all three must hold; v2 = live):
  1. 5-fold CV (same folds): v3 top-1 WER < v2 with the paired sentence-bootstrap 95 % CI of (v3 - v2) excluding 0
  2. fresh held-out split (data/personal/lora_manifest.csv split=test, never trained on): v3 top-1 WER < v2
  3. normal speech (eval/manifest.csv condition=normal, the user's clear speech): v3 WER <= v2 WER
The live switch itself (rollback copy, backend restart, health check, auto-rollback) is done by the orchestrator, not here.
Writes logs/stack_cv.json and docs/stack-v3.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ANKAHI_CLOUD_RETRY"] = "0"

import eval.cv_personal as cv  # noqa: E402
import eval.cv_sweep as swm  # noqa: E402

A = ROOT / "data" / "adapters"
OUT = ROOT / "logs" / "stack_cv.json"
MD = ROOT / "docs" / "stack-v3.md"
V2 = {"hi": "sw_seeds_hi_avg3", "en": "sw_seeds_en_en_avg3"}
V2_SEED1 = {"hi": "sw_sweep_lr_x2", "en": "sw_sweep_en_aug"}  # the v2 recipe's seed-1234 CV run
M = "wer_strict"


def spec(lang: str) -> dict:
    if lang == "hi":
        s = dict(cv.CONFIGS["v1"]["rows"]["hi_vaani_personal"], init=str(A / "TORGO_DYS_HI_ALL"), lr=2e-4)
    else:
        s = dict(cv.CONFIGS["v1"]["rows"]["en_personal"], init=str(A / "TORGO_DYS_EN_ALL"), lr=2e-4)
    return dict(s, augment=True, eval_every=s["eval_every"] * 3)


def load_state() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def save_state(st: dict) -> None:
    OUT.write_text(json.dumps(st, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def run_cv(langs: list[str]) -> None:
    from datetime import datetime, timedelta

    st = load_state()
    end = datetime.now() + timedelta(hours=6)
    sw = swm.Sweep(end, end, end)
    for lang in langs:
        takes = cv.load_takes()
        t = takes[takes["lang"] == lang].reset_index(drop=True)
        paths, sids = list(t["path"]), list(t["sentence_id"])

        def load(name):
            d = json.loads((cv.CV_DATA / name / "cand.json").read_text(encoding="utf-8"))
            return [d[p] for p in paths]

        # first-seed gate (saves GPU): seed 1234 of the stack vs seed 1234 of the v2 recipe on the same folds; the
        # 3-seed average is only worth training if the stack's single seed is at least as good.
        s1 = sw.score(lang, f"{lang}_seed1234", dict(spec(lang), seed=1234), "stack")
        first = swm.cfg_name(lang, "stack", f"{lang}_seed1234")
        rows1 = {"v2_seed1234": load(V2_SEED1[lang]), "v3_seed1234": load(first)}
        sm = cv.summarize_rows({k: (v, sids) for k, v in rows1.items()}, [("v3_seed1234", "v2_seed1234")])
        d1 = sm["paired"]["v3_seed1234 - v2_seed1234"]["top1"]
        gate = {"v2_seed1234": sm["rows"]["v2_seed1234"]["top1"][M], "v3_seed1234": sm["rows"]["v3_seed1234"]["top1"][M],
                "delta": d1["delta"][M], "ci95": d1["ci95"][M]}
        if s1 is None or d1["delta"][M] > 0:
            st.setdefault(lang, {})["cv"] = {"pass": False, "n_takes": len(paths), "first_seed_gate": gate,
                                             "rows": {k: {kind: r[kind][M] for kind in ("top1", "best3")} for k, r in sm["rows"].items()},
                                             "v3_minus_v2": {"top1": {"delta": d1["delta"][M], "ci95": d1["ci95"][M]}},
                                             "note": "stopped after seed 1234: the stack's single seed is worse than v2's seed 1234"}
            save_state(st)
            print(lang, "first-seed gate FAIL", gate, flush=True)
            continue
        recs = swm.seeds_and_average(sw, lang, spec(lang), "stack")
        avg_name = swm.cfg_name(lang, "stack", f"{lang}_avg3")

        rows = {"v2": load(V2[lang]), "v3": load(avg_name)}
        for sd in (1234, 1, 2):
            n = swm.cfg_name(lang, "stack", f"{lang}_seed{sd}")
            if (cv.CV_DATA / n / "cand.json").exists():
                rows[f"v3_seed{sd}"] = load(n)
        summ = cv.summarize_rows({k: (v, sids) for k, v in rows.items()}, [("v3", "v2")])
        p = summ["paired"]["v3 - v2"]
        st.setdefault(lang, {})["cv"] = {
            "rows": {k: {kind: r[kind][M] for kind in ("top1", "best3")} for k, r in summ["rows"].items()},
            "v3_minus_v2": {kind: {"delta": p[kind]["delta"][M], "ci95": p[kind]["ci95"][M]} for kind in ("top1", "best3")},
            "pass": bool(p["top1"]["delta"][M] < 0 and p["ci_excludes_zero_top1"][M]), "first_seed_gate": gate,
            "n_takes": len(paths), "seed_records": {k: (v or {}).get("cand", {}).get("top1", {}).get(M) for k, v in recs.items()}}
        save_state(st)
        print(lang, json.dumps(st[lang]["cv"]["rows"]), "pass" if st[lang]["cv"]["pass"] else "FAIL", flush=True)
    write_md(st)


def train_production(lang: str) -> Path:
    """3 seeds on the same train/dev split as v1/v2, then exact average -> data/adapters/DHRUV_<LANG>_V3."""
    from eval.lora_avg import average_adapters

    s = spec(lang)
    name = f"DHRUV_{lang.upper()}_V3"
    if (A / name / "meta.json").exists():
        return A / name
    for sd in (1234, 1, 2):
        out = A / f"{name}_s{sd}"
        if (out / "meta.json").exists():
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "asr_lora_train.py"), "--base", s["base"],
               "--manifest", str(ROOT / "data" / "personal" / f"lora_manifest_{lang}.csv"), "--name", out.name,
               "--encoder-layers", str(s["encoder_layers"]), "--rank", "16", "--dropout", "0.1", "--lr", str(s["lr"]),
               "--epochs", "8", "--batch-size", "4", "--eval-every", str(s["eval_every"]), "--patience", "3", "--augment",
               "--init-adapter", s["init"], "--seed", str(sd), "--min-free-gb", "2.3", "--log-every", "6", "--max-minutes", "30"]
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"production training failed {out.name}: {(r.stderr or '')[-400:]}")
    average_adapters([A / f"{name}_s{sd}" for sd in (1234, 1, 2)], A / name)
    return A / name


def decode_set(rows, lang: str, base: str, adapter: str) -> dict:
    import soundfile as sf

    from ankahi.asr import models, transcribe
    from ankahi.asr.metrics import score_all

    E = E3 = N = 0
    for w, ref in rows:
        a = sf.read(str(ROOT / w), dtype="float32")[0]
        if a.ndim > 1:
            a = a.mean(axis=1)
        hs = [h.text for h in transcribe(a, lang, user_id=adapter, n_best=5, model=base).hypotheses] or [""]
        n = max(1, len(ref.split()))
        E += score_all(ref, hs[0], lang)[M] * n
        E3 += min(score_all(ref, h, lang)[M] for h in hs[:3]) * n
        N += n
    models.unload()
    return {"top1": round(E / N, 4), "best3": round(E3 / N, 4), "n": len(rows)}


def run_gates(langs: list[str]) -> None:
    import pandas as pd

    os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"
    st = load_state()
    man = pd.read_csv(ROOT / "data" / "personal" / "lora_manifest.csv", keep_default_na=False)
    ev = pd.read_csv(ROOT / "eval" / "manifest.csv", keep_default_na=False)
    for lang in langs:
        g = st.get(lang, {})
        if not g.get("cv", {}).get("pass"):
            g["decision"] = "keep v2: CV gate failed (v3 not reliably better than v2 on the 5-fold CV)"
            st[lang] = g
            continue
        base = "indicwhisper-hi" if lang == "hi" else "turbo"
        v2 = f"DHRUV_{lang.upper()}_V2"
        v3 = train_production(lang).name
        ho = man[(man["lang"] == lang) & (man["split"] == "test")]
        ho_rows = list(zip(ho["wav"], ho["reference"]))
        nm = ev[(ev["lang"] == lang) & (ev["condition"] == "normal")]
        nm_rows = list(zip(nm["path"], nm["reference"]))
        g["heldout"] = {"v2": decode_set(ho_rows, lang, base, v2), "v3": decode_set(ho_rows, lang, base, v3)}
        g["normal"] = {"v2": decode_set(nm_rows, lang, base, v2), "v3": decode_set(nm_rows, lang, base, v3)}
        ok_ho = g["heldout"]["v3"]["top1"] < g["heldout"]["v2"]["top1"]
        ok_nm = g["normal"]["v3"]["top1"] <= g["normal"]["v2"]["top1"]
        g["gates"] = {"cv": True, "heldout": ok_ho, "normal_not_worse": ok_nm}
        g["decision"] = ("PROMOTE v3 (all gates pass)" if ok_ho and ok_nm else
                         "keep v2: " + ", ".join(x for x, ok in (("held-out not better", ok_ho), ("normal speech worse", ok_nm)) if not ok))
        g["v3_adapter"] = v3
        st[lang] = g
        save_state(st)
        print(lang, g["decision"], g["heldout"], g["normal"], flush=True)
    save_state(st)
    write_md(st)


def write_md(st: dict) -> None:
    def p(x):
        return f"{100 * x:.1f} %"

    L = ["# v3 candidate: TORGO-dysarthric stage-1 stacked under the personal adapter", "",
         "Generated by `eval/stack_cv.py`. hi: IndicWhisper → Vaani XL → TORGO-dysarthric (all 8 speakers, 5 min each, English "
         "labels, encoder only) → personal; en: turbo → TORGO-dysarthric → personal. Personal stage = v2 recipe (augmentation, "
         "3 seeds, exact average). Promotion needs: CV better than v2 with CI excluding 0, held-out better, normal speech not worse.", ""]
    for lang, g in st.items():
        c = g.get("cv")
        if not c:
            continue
        d = c["v3_minus_v2"]["top1"]
        L += [f"## {lang}", "", "| row | top-1 WER | best-of-3 WER |", "|---|---|---|"]
        for k, r in c["rows"].items():
            L.append(f"| {k} | {p(r['top1'])} | {p(r['best3'])} |")
        L += ["", f"CV (n={c['n_takes']}): v3 − v2 top-1 {100 * d['delta']:+.1f} pts [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] → "
              f"{'pass' if c['pass'] else 'fail'}."]
        if "heldout" in g:
            L.append(f"Held-out (n={g['heldout']['v2']['n']}): v2 {p(g['heldout']['v2']['top1'])} vs v3 {p(g['heldout']['v3']['top1'])}. "
                     f"Normal speech (n={g['normal']['v2']['n']}): v2 {p(g['normal']['v2']['top1'])} vs v3 {p(g['normal']['v3']['top1'])}.")
        L += [f"**Decision: {g.get('decision', 'pending')}**", ""]
    MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "gates"])
    ap.add_argument("--langs", default="hi,en")
    a = ap.parse_args()
    (run_cv if a.mode == "cv" else run_gates)(a.langs.split(","))


if __name__ == "__main__":
    main()
