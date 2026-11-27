"""M1 ASR benchmark: n-best for every clip, default model + whisper-large-v3 for hi/ta.

Reads eval/manifest.csv (path,lang,speaker,condition,simulated,reference). If it is
missing, falls back to the public smoke clips (scripts/asr_smoke_audio.py).
Writes:
    logs/m1_nbest.jsonl   one line per (clip, model): hypotheses, scores, timing
    docs/asr-notes.md     settings, peak VRAM, load times, per-clip latency p50
Accuracy is NOT computed here; the evaluator grades from the jsonl.

    uv run python scripts/asr_benchmark.py [--n-best 5] [--no-large-v3] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ankahi.asr import models, transcribe  # noqa: E402
from ankahi.asr.nbest import MAX_SECONDS, SR  # noqa: E402

MANIFEST = ROOT / "eval" / "manifest.csv"
LOG = ROOT / "logs" / "m1_nbest.jsonl"
NOTES = ROOT / "docs" / "asr-notes.md"


def load_clips(manifest: Path, limit: int | None) -> tuple[list[dict], str]:
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        source = str(manifest.relative_to(ROOT)) if manifest.is_relative_to(ROOT) else str(manifest)
    else:
        from asr_smoke_audio import ensure_smoke

        rows = [
            {**i, "speaker": "public", "condition": "smoke", "simulated": "false"} for i in ensure_smoke()
        ]
        source = "smoke clips (librispeech_asr_dummy, FLEURS dev); eval/manifest.csv not found"
    clips = []
    for r in rows:
        p = Path(r["path"])
        r["abspath"] = str(p if p.is_absolute() else ROOT / p)
        clips.append(r)
    if limit:
        kept, count = [], {}
        for c in clips:
            if count.get(c["lang"], 0) < limit:
                kept.append(c)
                count[c["lang"]] = count.get(c["lang"], 0) + 1
        clips = kept
    return clips, source


def read_audio(path: str) -> np.ndarray:
    a, sr = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a.astype(np.float32)


def plan(clips: list[dict], large_v3: bool) -> dict[str, list[dict]]:
    """model key -> clips; grouped by model so each model is loaded once."""
    jobs: dict[str, list[dict]] = {}
    for c in clips:
        keys = [models.resolve(c["lang"]).key]
        if large_v3 and c["lang"] in ("hi", "ta"):
            keys.append("large-v3")
        for k in keys:
            jobs.setdefault(k, []).append(c)
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--n-best", type=int, default=5)
    ap.add_argument("--no-large-v3", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="max clips per language")
    args = ap.parse_args()

    clips, source = load_clips(args.manifest, args.limit)
    jobs = plan(clips, not args.no_large_v3)
    cuda = torch.cuda.is_available()
    LOG.parent.mkdir(exist_ok=True)
    summary = []
    run_ts = time.strftime("%Y-%m-%dT%H:%M:%S")

    with LOG.open("w", encoding="utf-8") as log:
        for key, todo in jobs.items():
            spec = models.REGISTRY[key]
            models.unload()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            loaded = models.get(spec)
            weights_mb = torch.cuda.memory_allocated() / 2**20 if cuda else 0.0
            lat, durs, skipped, warm_ms = [], [], 0, None
            for i, c in enumerate(todo):
                audio = read_audio(c["abspath"])
                if len(audio) / SR > MAX_SECONDS:
                    skipped += 1
                    print(f"SKIP >30s {c['path']}")
                    continue
                if warm_ms is None:  # first call pays CUDA/cuDNN warm-up; measured, then repeated
                    warm_ms = transcribe(audio, c["lang"], n_best=args.n_best, model=key).timing.ms
                res = transcribe(audio, c["lang"], n_best=args.n_best, model=key)
                lat.append(res.timing.ms)
                durs.append(len(audio) / SR)
                rec = {
                    "run": run_ts,
                    "path": c["path"],
                    "lang": c["lang"],
                    "speaker": c.get("speaker"),
                    "condition": c.get("condition"),
                    "simulated": c.get("simulated"),
                    "reference": c.get("reference", ""),
                    "model": spec.model_id,
                    "model_key": key,
                    "default_model": key == models.resolve(c["lang"]).key,
                    "audio_s": round(len(audio) / SR, 2),
                    "hypotheses": [h.text for h in res.hypotheses],
                    "scores": [h.score for h in res.hypotheses],
                    "n_distinct": len(res.hypotheses),
                    "timing_ms": res.timing.ms,
                    "adapter_id": res.adapter_id,
                }
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                print(f"[{key}] {c['lang']} {Path(c['path']).name} {res.timing.ms:.0f} ms, {len(res.hypotheses)} hyps")
                for h in res.hypotheses:
                    print(f"    {h.rank} {h.score:+.3f} {h.text}")
            peak_mb = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
            summary.append({
                "key": key,
                "model_id": spec.model_id,
                "device": loaded.device,
                "dtype": str(loaded.dtype).replace("torch.", ""),
                "load_ms": loaded.load_ms,
                "weights_mb": weights_mb,
                "peak_mb": peak_mb,
                "n": len(lat),
                "skipped": skipped,
                "warm_ms": warm_ms,
                "p50": statistics.median(lat) if lat else None,
                "max": max(lat) if lat else None,
                "audio_s": statistics.median(durs) if durs else None,
            })
    models.unload()
    write_notes(summary, source, args, len(clips))
    print(f"\nwrote {LOG.relative_to(ROOT)} and {NOTES.relative_to(ROOT)}")


def write_notes(summary: list[dict], source: str, args, n_clips: int) -> None:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    import transformers

    lines = [
        "# ASR notes (asr-engineer)",
        "",
        "Generated by `scripts/asr_benchmark.py`; rerun to refresh. Accuracy is graded by the evaluator",
        "from `logs/m1_nbest.jsonl`, not here.",
        "",
        "## Settings",
        "",
        "- Entry point: `ankahi.asr.transcribe(audio, lang, user_id=None, n_best=5, *, model=None, num_beams=None)`.",
        "- Default models: en = `openai/whisper-large-v3-turbo`; hi/ta = AI4Bharat IndicWhisper",
        "  (whisper-medium fine-tune, Vistaar zips, MIT) under `models/indicwhisper/<lang>/`.",
        "  `model=\"large-v3\"` selects `openai/whisper-large-v3` (benchmark option). Hub weights cache in `models/hf/`.",
        "- n-best: generic `GenerationMixin.generate` with explicit prompt",
        "  `<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>`, beam search",
        "  `num_beams = max(8, n_best + 3)`, all beams returned, `length_penalty=1.0`, `forced_decoder_ids=None`.",
        "  (Whisper's own `generate(num_return_sequences>1)` returns identical copies.)",
        "- Score: mean log-prob of generated tokens (EOS included, prompt excluded) from",
        "  `compute_transition_scores`. Texts deduped after whitespace normalisation, sorted by score,",
        "  ranks 0..k-1. Case/punctuation variants count as distinct hypotheses.",
        "- Clips must be <= 30 s (ValueError otherwise). fp16 on CUDA, fp32 on CPU.",
        "- VRAM: one ASR model resident at a time; switching model unloads the previous one",
        "  (`del` + `torch.cuda.empty_cache()`).",
        "- Timing: `timed(\"asr\")` covers features + beam search + decode. Model load is outside it",
        "  (`models.STATS.load_ms`). Latency below excludes the first (warm-up) call per model.",
        "- Metrics: `ankahi.asr.metrics` (`normalize`, `wer`, `cer`, `oracle`). Normalisation is NFC, lowercase,",
        "  strip punctuation incl. । ॥, collapse spaces, and for hi strip nukta. Report CER as well as WER for hi/ta.",
        "- No LoRA adapters yet: `adapter_id` is always None.",
        "",
        f"## Last run ({time.strftime('%Y-%m-%d %H:%M')})",
        "",
        f"- Hardware: {gpu}; torch {torch.__version__}; transformers {transformers.__version__}.",
        f"- Clips: {n_clips} from {source}. n_best={args.n_best}.",
        "",
        "| model | device/dtype | load (ms) | weights VRAM (MB) | peak VRAM (MB) | clips | median clip (s) | warm-up (ms) | p50 latency (ms) | max (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        f = lambda v: "-" if v is None else f"{v:.0f}"  # noqa: E731
        med = "-" if s["audio_s"] is None else f"{s['audio_s']:.1f}"
        lines.append(
            f"| `{s['model_id']}` | {s['device']}/{s['dtype']} | {f(s['load_ms'])} | {f(s['weights_mb'])} | {f(s['peak_mb'])} "
            f"| {s['n']} | {med} | {f(s['warm_ms'])} | {f(s['p50'])} | {f(s['max'])} |"
        )
    lines += [
        "",
        "Peak VRAM = `torch.cuda.max_memory_allocated()` from model load through the last clip",
        "(reset per model). Load time includes reading weights from disk (first load after a reboot is slower).",
        "",
    ]
    NOTES.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
