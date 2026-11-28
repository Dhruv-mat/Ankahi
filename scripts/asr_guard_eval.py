"""Dev-only evaluation of repetition / length-guard settings (NOT a headline result).

    py -3.11 -m uv run python scripts/asr_guard_eval.py run [--configs ...] [--langs en hi ta]
    py -3.11 -m uv run python scripts/asr_guard_eval.py report

Dev material (train / validation material only):
  * FLEURS *validation* clips (data/asr_guard/dev, 20 per language) under clean / slow_slurred /
    whisper / severe degradation (eval/degrade.py)
  * "repeat2": the clean clip played twice (legitimate repetition; reference = ref + ref)
  * 8 s of low-level noise (loop bait), 2 per language
  * TORGO (en) dysarthric speakers: random train/val rows (never test), single words and sentences
Raw hypotheses (collapse OFF) are cached per config in data/asr_guard/hyps_<cfg>.json; the
post-hoc collapse is applied offline in `report` (it only rewrites text, it cannot change decoding).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from ankahi.asr import models, nbest  # noqa: E402
from ankahi.asr.metrics import normalize, wer  # noqa: E402

OUT = ROOT / "data" / "asr_guard"
SR = 16000
N_TORGO_PER_SPK = 8

CONFIGS = {
    "base": dict(length_cap=False),  # = behaviour before the guard (max_new_tokens = 444 - 4)
    "cap": dict(length_cap=True),
    "nr3": dict(length_cap=True, no_repeat_ngram_size=3),
    "nr4": dict(length_cap=True, no_repeat_ngram_size=4),
    "nr5": dict(length_cap=True, no_repeat_ngram_size=5),
    "rp1.1": dict(length_cap=True, repetition_penalty=1.1),
    "rp1.2": dict(length_cap=True, repetition_penalty=1.2),
    "rp1.3": dict(length_cap=True, repetition_penalty=1.3),
}


def dev_items() -> list[dict]:
    import degrade
    from asr_torgo_prep import load_audio, read_split

    items: list[dict] = []
    dev = json.loads((OUT / "dev" / "dev.json").read_text(encoding="utf-8"))
    for r in dev:
        x, sr = sf.read(ROOT / r["path"], dtype="float32")
        assert sr == SR
        for cond in ("clean", "slow_slurred", "whisper", "severe"):
            items.append({"id": f"{r['clip_id']}|{cond}", "lang": r["lang"], "cond": cond,
                          "audio": degrade.apply(x, cond, r["clip_id"]), "ref": r["reference"]})
        if int(r["clip_id"].split("_")[1]) < 10:
            gap = np.zeros(int(0.3 * SR), dtype=np.float32)
            items.append({"id": f"{r['clip_id']}|repeat2", "lang": r["lang"], "cond": "repeat2",
                          "audio": np.concatenate([x, gap, x]), "ref": r["reference"] + " " + r["reference"]})
    for lang in ("hi", "en", "ta"):
        for j, sd in enumerate((0.002, 0.02)):
            rng = np.random.default_rng(100 + j)
            items.append({"id": f"{lang}_noise{j}", "lang": lang, "cond": "noise",
                          "audio": (rng.normal(0, sd, 8 * SR)).astype(np.float32), "ref": ""})
    rows = []
    for f in sorted((ROOT / "data/torgo/splits").glob("*_train.csv")):
        spk = f.name.split("_")[0]
        d = pd.concat([read_split(spk, "train"), read_split(spk, "val")]).reset_index(drop=True)
        rows.append(d.sample(n=min(N_TORGO_PER_SPK, len(d)), random_state=7))
    tdf = pd.concat(rows).reset_index(drop=True)
    for (_, r), a in zip(tdf.iterrows(), load_audio(tdf)):
        items.append({"id": f"torgo|{r['spk']}|{r['path']}", "lang": "en", "cond": "torgo",
                      "audio": a, "ref": r["transcription"]})
    return items


def decode_retry(loaded, audio, lang):
    import torch

    for _ in range(20):
        try:
            return nbest.decode_nbest(loaded.model, loaded.processor, audio, lang, n_best=5)
        except torch.cuda.OutOfMemoryError:
            print("OOM, waiting 30 s", flush=True)
            torch.cuda.empty_cache()
            time.sleep(30)
    raise RuntimeError("persistent OOM")


def run(cfg_names: list[str], langs: list[str], model_override: dict[str, str] | None = None, tag: str = "") -> None:
    items = dev_items()
    print(f"{len(items)} dev items", flush=True)
    base_guard = nbest.GUARD
    for lang in langs:
        spec = models.resolve(lang, (model_override or {}).get(lang))
        loaded = models.get(spec)
        its = [i for i in items if i["lang"] == lang]
        for name in cfg_names:
            path = OUT / f"hyps_{tag}{name}.json"
            cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if cache.get("_lang_done", {}).get(lang):
                continue
            kw = dict(collapse_k=0, no_repeat_ngram_size=0, repetition_penalty=1.0) | CONFIGS[name]
            nbest.GUARD = replace(base_guard, **kw)
            t0 = time.time()
            for it in its:
                pairs = decode_retry(loaded, it["audio"], lang)
                cache[it["id"]] = {"lang": lang, "cond": it["cond"], "ref": it["ref"],
                                   "dur": round(len(it["audio"]) / SR, 2), "hyps": pairs}
            cache.setdefault("_lang_done", {})[lang] = round(time.time() - t0, 1)
            path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"{tag}{name} {lang}: {len(its)} clips, {time.time() - t0:.0f} s", flush=True)
    nbest.GUARD = base_guard


def is_loop(text: str, ref: str) -> bool:
    """Loop = a >3x consecutive repeat is present, or the hypothesis is > 3x ref words + 5."""
    n = len(text.split())
    return nbest.collapse_loops(text, 3) != " ".join(text.split()) or n > 3 * len(ref.split()) + 5


DEGRADED = ("slow_slurred", "whisper", "severe", "noise", "torgo")


def report(tag: str = "", cfgs: list[str] | None = None) -> dict:
    out: dict = {}
    for name in cfgs or CONFIGS:
        path = OUT / f"hyps_{tag}{name}.json"
        if not path.exists():
            continue
        cache = json.loads(path.read_text(encoding="utf-8"))
        for post in (False, True):
            agg: dict = {}
            for cid, r in cache.items():
                if cid.startswith("_"):
                    continue
                hyps = r["hyps"] or [["", 0]]
                if post:
                    best: dict = {}
                    for t, s in hyps:
                        t = nbest.collapse_loops(t, 3)
                        k = normalize(t, r["lang"])
                        if k not in best or s > best[k][1]:
                            best[k] = (t, s)
                    hyps = sorted(best.values(), key=lambda x: -x[1])
                top = hyps[0][0]
                groups = [f"{r['lang']}|{r['cond']}", f"{r['lang']}|ALL", "ALL|ALL"]
                if r["cond"] in DEGRADED:
                    groups.append("ALL|degraded")
                for grp in groups:
                    a = agg.setdefault(grp, {"n": 0, "loop_top1": 0, "loop_any": 0, "wer_cap1": 0.0, "wc": []})
                    a["n"] += 1
                    a["loop_top1"] += is_loop(top, r["ref"])
                    a["loop_any"] += any(is_loop(t, r["ref"]) for t, _ in hyps)
                    if r["ref"]:
                        a["wer_cap1"] += min(1.0, wer(r["ref"], top, r["lang"]))
                        a["wc"].append(len(top.split()) / max(1, len(r["ref"].split())))
            out[f"{name}{'+collapse' if post else ''}"] = {
                g: {"n": a["n"], "loop_top1_%": round(100 * a["loop_top1"] / a["n"], 1),
                    "loop_any_%": round(100 * a["loop_any"] / a["n"], 1),
                    "mean_wer_cap1_%": round(100 * a["wer_cap1"] / max(1, len(a["wc"])), 1),
                    "median_wc_ratio": round(float(np.median(a["wc"])), 2) if a["wc"] else None,
                    "min_wc_ratio": round(float(np.min(a["wc"])), 2) if a["wc"] else None}
                for g, a in sorted(agg.items())}
    (ROOT / "logs" / f"asr_guard_dev_report{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--langs", nargs="*", default=["en", "hi", "ta"])
    ap.add_argument("--model", default=None, help="override model key for all langs, e.g. large-v3")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.configs, a.langs, {lg: a.model for lg in a.langs} if a.model else None, a.tag)
    else:
        res = report(a.tag, a.configs)
        for k, v in res.items():
            print(k)
            for g in ("ALL|ALL", "ALL|degraded", "en|torgo", "en|clean", "hi|clean", "ta|clean", "en|repeat2",
                      "hi|repeat2", "ta|repeat2", "en|noise", "hi|noise", "ta|noise"):
                if g in v:
                    print("  ", g, v[g])


if __name__ == "__main__":
    main()
