"""Cache ASR n-best for every clip in eval/synth_manifest.csv (resumable).

    py -3.11 -m uv run python -m eval.cache_nbest

Calls the public `ankahi.asr.transcribe(audio, lang, n_best=5)` with default models
and appends one JSON line per clip to logs/synth_nbest.jsonl. Clips already in the
cache are skipped. Clips are processed grouped by language so the single-slot
model loader swaps models only twice. On CUDA OOM (GPU is shared) it waits and
retries.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "eval" / "synth_manifest.csv"
CACHE = ROOT / "logs" / "synth_nbest.jsonl"
N_BEST = 5
OOM_WAIT_S = 45
OOM_RETRIES = 40


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_cache(path: Path = CACHE) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["path"]] = r
    return out


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def main() -> None:
    import torch

    from ankahi.asr import transcribe

    rows = load_manifest()
    done = load_cache()
    todo = [r for r in rows if r["path"] not in done]
    todo.sort(key=lambda r: ("en", "hi", "ta").index(r["lang"]))
    print(f"{len(rows)} clips, {len(done)} cached, {len(todo)} to do", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    for i, r in enumerate(todo):
        audio, sr = sf.read(ROOT / r["path"], dtype="float32")
        assert sr == 16000 and audio.ndim == 1, r["path"]
        for attempt in range(OOM_RETRIES):
            try:
                res = transcribe(audio, r["lang"], n_best=N_BEST)
                break
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print(f"CUDA OOM on {r['path']} (attempt {attempt + 1}); waiting {OOM_WAIT_S}s", flush=True)
                time.sleep(OOM_WAIT_S)
        else:
            sys.exit("giving up after repeated CUDA OOM")
        rec = {
            "path": r["path"], "lang": r["lang"], "speaker": r["speaker"], "condition": r["condition"],
            "simulated": r["simulated"], "reference": r["reference"],
            "hypotheses": [[h.text, h.score, h.rank] for h in res.hypotheses],
            "model_id": res.model_id, "asr_ms": res.timing.ms, "audio_s": round(audio.size / 16000, 3),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"[{i + 1}/{len(todo)}] {r['path']} {res.timing.ms:.0f} ms", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
