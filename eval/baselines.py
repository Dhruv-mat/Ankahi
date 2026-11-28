"""ASR baselines (top-1 only) for hi/en clips, cached and resumable.

    py -3.11 -m uv run python -m eval.baselines [synth|real|all]

Two baselines, run for the synthetic set and (when eval/manifest.csv exists) the real clips:
  * Sarvam saaras:v4 via ankahi.fallback.sarvam.stt (commercial cloud API; exact WAV bytes sent).
    Failures (after retry+backoff) are recorded with an `error` field, never dropped.
  * Whisper large-v3 (general multilingual) for Hindi only, via ankahi.asr.transcribe(model="large-v3")
    with n_best=5; top-1 and all 5 hypotheses are cached.
Caches: logs/{synth,real}_sarvam_stt.jsonl, logs/{synth,real}_whisper_large_hi.jsonl.
Records with an error are retried on the next run; records with text are kept.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
SETS = {
    "synth": {"manifest": ROOT / "eval" / "synth_manifest.csv"},
    "real": {"manifest": ROOT / "eval" / "manifest.csv"},
}
for _k, _v in SETS.items():
    _v["sarvam"] = LOGS / f"{_k}_sarvam_stt.jsonl"
    _v["whisper"] = LOGS / f"{_k}_whisper_large_hi.jsonl"

LANGS = ("hi", "en")
RETRIES = 6
OOM_WAIT_S = 45
OOM_RETRIES = 40


def load_manifest(path: Path) -> list[dict]:
    """Rows with path, lang, condition, reference. Real manifest may name the text column
    `reference`, `reference_text`, `text` or `transcript`."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "reference" not in r:
            for k in ("reference_text", "text", "transcript", "ref"):
                if k in r:
                    r["reference"] = r[k]
                    break
        r["path"] = r["path"].replace("\\", "/")
    return [r for r in rows if r.get("lang") in LANGS]


def load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["path"]] = r  # last record wins (a later success supersedes an earlier error)
    return out


def _append(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_sarvam(rows: list[dict], cache_path: Path) -> None:
    from ankahi.config import SARVAM_API_KEY
    from ankahi.fallback.sarvam import SarvamError, stt

    done = load_jsonl(cache_path)
    todo = [r for r in rows if not (r["path"] in done and not done[r["path"]].get("error"))]
    print(f"sarvam: {len(rows)} clips, {len(rows) - len(todo)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    if not SARVAM_API_KEY:
        sys.exit("SARVAM_API_KEY not set (.env)")
    LOGS.mkdir(exist_ok=True)
    for i, r in enumerate(todo):
        wav = (ROOT / r["path"]).read_bytes()
        text, err, ms = "", None, None
        for attempt in range(RETRIES):
            t0 = time.perf_counter()
            try:
                text = stt(wav, r["lang"], SARVAM_API_KEY)
                ms = round((time.perf_counter() - t0) * 1000, 1)
                err = None
                break
            except SarvamError as e:
                err = str(e)[:300]
                time.sleep(min(2 ** attempt, 30))
        _append(cache_path, {"path": r["path"], "lang": r["lang"], "condition": r["condition"], "text": text,
                             "ms": ms, "error": err, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if i % 20 == 0 or err:
            print(f"[{i + 1}/{len(todo)}] {r['path']} {'ERR ' + err if err else f'{ms:.0f} ms'}", flush=True)


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def run_whisper_large_hi(rows: list[dict], cache_path: Path) -> None:
    rows = [r for r in rows if r["lang"] == "hi"]
    done = load_jsonl(cache_path)
    todo = [r for r in rows if r["path"] not in done]
    print(f"whisper large-v3 (hi): {len(rows)} clips, {len(rows) - len(todo)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    import soundfile as sf
    import torch

    from ankahi.asr import transcribe

    LOGS.mkdir(exist_ok=True)
    for i, r in enumerate(todo):
        audio, sr = sf.read(ROOT / r["path"], dtype="float32")
        assert sr == 16000 and audio.ndim == 1, r["path"]
        for attempt in range(OOM_RETRIES):
            try:
                res = transcribe(audio, "hi", n_best=5, model="large-v3")
                break
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                torch.cuda.empty_cache()
                print(f"CUDA OOM on {r['path']} (attempt {attempt + 1}); waiting {OOM_WAIT_S}s", flush=True)
                time.sleep(OOM_WAIT_S)
        else:
            sys.exit("giving up after repeated CUDA OOM")
        _append(cache_path, {"path": r["path"], "lang": "hi", "condition": r["condition"],
                             "hypotheses": [[h.text, h.score, h.rank] for h in res.hypotheses],
                             "model_id": res.model_id, "ms": res.timing.ms, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if i % 10 == 0:
            print(f"[{i + 1}/{len(todo)}] {r['path']} {res.timing.ms:.0f} ms", flush=True)


def run_set(name: str) -> bool:
    s = SETS[name]
    if not s["manifest"].exists():
        return False
    rows = [r for r in load_manifest(s["manifest"]) if (ROOT / r["path"]).exists()]
    if not rows:
        return False
    run_sarvam(rows, s["sarvam"])
    run_whisper_large_hi(rows, s["whisper"])
    return True


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (SETS if which == "all" else [which]):
        run_set(name)


if __name__ == "__main__":
    main()
