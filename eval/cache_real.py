"""Cache M1 n-best and M2 correction for the user's real clips (eval/manifest.csv); resumable.

    py -3.11 -m uv run python -m eval.cache_real [nbest|correct|all]

Writes logs/real_nbest.jsonl (same record layout as logs/synth_nbest.jsonl) and
logs/real_corrected.jsonl (same layout as logs/synth_corrected.jsonl). Audio is scored as
recorded (no trimming). The corrector only receives the ASR result: no reference, no condition.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import soundfile as sf

from eval import cache_nbest as cn

ROOT = cn.ROOT
MANIFEST = ROOT / "eval" / "manifest.csv"
NBEST = ROOT / "logs" / "real_nbest.jsonl"
CORR = ROOT / "logs" / "real_corrected.jsonl"
ORDER = ("normal", "whisper", "slurred")


def manifest() -> list[dict]:
    rows = cn.load_manifest(MANIFEST)
    for r in rows:
        r["path"] = r["path"].replace("\\", "/")
    return [r for r in rows if r["lang"] in ("hi", "en") and (ROOT / r["path"]).exists()]


def run_nbest() -> None:
    rows = manifest()
    done = cn.load_cache(NBEST)
    todo = [r for r in rows if r["path"] not in done]
    todo.sort(key=lambda r: ("en", "hi").index(r["lang"]))
    print(f"nbest: {len(rows)} clips, {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    import torch

    from ankahi.asr import transcribe

    for i, r in enumerate(todo):
        audio, sr = sf.read(ROOT / r["path"], dtype="float32")
        assert sr == 16000 and audio.ndim == 1, r["path"]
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
        rec = {"path": r["path"], "lang": r["lang"], "speaker": r["speaker"], "condition": r["condition"],
               "simulated": r["simulated"], "reference": r["reference"],
               "hypotheses": [[h.text, h.score, h.rank] for h in res.hypotheses],
               "model_id": res.model_id, "asr_ms": res.timing.ms, "audio_s": round(audio.size / 16000, 3),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with NBEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
        print(f"[{i + 1}/{len(todo)}] {r['path']} {c.mode} conf={c.confidence:.2f} {c.timing.ms:.0f} ms", flush=True)


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("nbest", "all"):
        run_nbest()
    if which in ("correct", "all"):
        run_correct()


if __name__ == "__main__":
    main()
