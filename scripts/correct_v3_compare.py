"""Compare correction prompt v2 vs v3 (confidence-aware) on the user's real clips.

    py -3.11 -m uv run python -m scripts.correct_v3_compare asr    # re-decode with word_conf -> logs/real_nbest_wc.jsonl
    py -3.11 -m uv run python -m scripts.correct_v3_compare llm [1[,0]]   # v2 / v3, skip rule on (1) and/or off (0) -> logs/correct_v3_compare.json

The cached logs/real_nbest.jsonl predates word-level confidence, so `asr` re-decodes the same 60 clips
with the current ASR (resumable). The corrector never sees references. WER/CER are scored here only.
"""

from __future__ import annotations

import json
import statistics
import sys
import time

import soundfile as sf

from ankahi.asr.metrics import cer, normalize, wer
from eval import cache_nbest as cn
from eval import cache_real as cr

ROOT = cn.ROOT
WC = ROOT / "logs" / "real_nbest_wc.jsonl"
OUT = ROOT / "logs" / "correct_v3_compare.json"


def run_asr() -> None:
    done = cn.load_cache(WC)
    todo = [r for r in cr.manifest() if r["path"] not in done]
    print(f"asr: {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    import torch

    from ankahi.asr import transcribe

    for i, r in enumerate(todo):
        audio, sr = sf.read(ROOT / r["path"], dtype="float32")
        for attempt in range(cn.OOM_RETRIES):
            try:
                res = transcribe(audio, r["lang"], n_best=cn.N_BEST)
                break
            except Exception as e:  # noqa: BLE001
                if not cn._is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print("CUDA OOM, waiting", flush=True)
                time.sleep(cn.OOM_WAIT_S)
        else:
            sys.exit("repeated OOM")
        rec = {"path": r["path"], "lang": r["lang"], "condition": r["condition"], "simulated": r["simulated"],
               "reference": r["reference"], "asr": res.model_dump(mode="json")}
        with WC.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i + 1}/{len(todo)}] {r['path']} {res.timing.ms:.0f} ms", flush=True)


def score(rows, outs):
    return dict(
        wer=statistics.mean(wer(r["reference"], o, r["lang"]) for r, o in zip(rows, outs)),
        cer=statistics.mean(cer(r["reference"], o, r["lang"]) for r, o in zip(rows, outs)),
        exact=sum(normalize(o, r["lang"]) == normalize(r["reference"], r["lang"]) for r, o in zip(rows, outs)),
    )


def run_llm() -> None:
    import os

    os.environ["ANKAHI_CLOUD_RETRY"] = "0"  # local Gemma only: no transcript leaves the machine
    from ankahi.correct import backends, correct, warmup
    from ankahi.types import ASRResult

    backends.TIMEOUT_S = float(os.getenv("COMPARE_TIMEOUT_S", "120"))  # GPU is shared during this run
    if not warmup():
        sys.exit("Ollama not reachable")
    rows = list(cn.load_cache(WC).values())
    asrs = [ASRResult.model_validate(r["asr"]) for r in rows]
    res: dict = {"n": len(rows), "n_with_word_conf": sum(bool(a.hypotheses[0].word_conf) for a in asrs)}
    res["top1"] = score(rows, [a.hypotheses[0].text for a in asrs])
    for skip in [s == "1" for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else (True,):
        for v in ("v2", "v3"):
            cs = [correct(a, [], [], "ollama", prompt_version=v, skip=skip) for a in asrs]
            outs = [c.sentence for c in cs]
            wrong = [normalize(o, r["lang"]) != normalize(r["reference"], r["lang"]) for r, o in zip(rows, outs)]
            conf = [c.needs_confirm for c in cs]
            nw, nc = sum(wrong), len(wrong) - sum(wrong)
            res[f"{v}_skip{int(skip)}"] = {
                **score(rows, outs),
                "per_lang": {l: score([r for r in rows if r["lang"] == l], [o for r, o in zip(rows, outs) if r["lang"] == l])
                             for l in ("en", "hi")},
                "needs_confirm": sum(conf), "catch": sum(f and w for f, w in zip(conf, wrong)) / max(1, nw),
                "false_flag": sum(f and not w for f, w in zip(conf, wrong)) / max(1, nc),
                "wrong": nw, "llm_calls": sum(c.backend not in ("skip", "none") for c in cs),
                "ms_p50": statistics.median(c.timing.ms for c in cs), "fallback": sum(c.mode == "fallback_top1" for c in cs),
                "changed_vs_top1": sum(normalize(o, r["lang"]) != normalize(a.hypotheses[0].text, r["lang"])
                                       for r, a, o in zip(rows, asrs, outs)),
            }
            print(v, "skip", skip, json.dumps({k: x for k, x in res[f"{v}_skip{int(skip)}"].items() if k != "per_lang"}), flush=True)
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"asr": run_asr, "llm": run_llm}[sys.argv[1]]()
