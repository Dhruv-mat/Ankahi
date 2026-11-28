"""Regenerate docs/results.md and docs/results.json from cached ASR n-best.

    py -3.11 -m uv run python -m eval.run_all

Inputs: logs/synth_nbest.jsonl (built by eval.cache_nbest from eval/synth_manifest.csv).
Per language x condition: N clips, top-1 WER/CER, oracle n-best WER/CER, LLM-corrected
WER/CER (only if `ankahi.correct` is importable and Ollama is reachable; otherwise
"pending"), and ASR latency p50/p95.

Aggregation: corpus-level rates. Each per-clip rate from ankahi.asr.metrics is
weighted by the normalised reference length (words for WER, characters for CER),
i.e. sum(errors) / sum(reference units). Oracle = per-clip minimum over the n-best,
then aggregated the same way. The corrector never sees the reference.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ankahi.asr.metrics import cer, normalize, oracle, wer
from eval.cache_nbest import CACHE, MANIFEST, load_cache, load_manifest
from eval.degrade import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
CORR_CACHE = ROOT / "logs" / "synth_corrected.jsonl"
OUT_MD = ROOT / "docs" / "results.md"
OUT_JSON = ROOT / "docs" / "results.json"
LANGS = ("hi", "en", "ta")
HEADER = "Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech)"


# ------------------------------------------------------------------ corrector


def corrector_status() -> tuple[object | None, str]:
    """Use ankahi.correct if importable and its Ollama backend warms up (host resolved by
    ankahi.correct.backends from OLLAMA_HOST; nothing hard-coded here)."""
    try:
        from ankahi.correct import correct_batch, warmup  # type: ignore
    except Exception as e:  # noqa: BLE001
        return None, f"pending (ankahi.correct not importable: {type(e).__name__})"
    if not warmup("ollama"):
        return None, "pending (ankahi.correct Ollama backend did not warm up)"
    return correct_batch, "ok (ankahi.correct, backend=ollama, history=[], vocab=[])"


def run_corrections(correct_batch, recs: list[dict], chunk: int = 10) -> dict[str, dict]:
    from ankahi.types import ASRResult, Hypothesis, Timing

    done: dict[str, dict] = {}
    if CORR_CACHE.exists():
        for line in CORR_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["path"]] = r
    todo = [r for r in recs if r["path"] not in done]
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        # Only ASR output goes to the corrector: no reference, no condition label.
        asrs = [ASRResult(
            lang=r["lang"],
            hypotheses=[Hypothesis(text=t, score=s, rank=k) for t, s, k in r["hypotheses"]],
            model_id=r["model_id"], adapter_id=None, timing=Timing(stage="asr", ms=r["asr_ms"]),
        ) for r in part]
        outs = correct_batch([(a, [], []) for a in asrs], backend="ollama")
        with CORR_CACHE.open("a", encoding="utf-8") as f:
            for r, c in zip(part, outs):
                out = {"path": r["path"], "sentence": c.sentence, "confidence": c.confidence, "mode": c.mode,
                       "source_rank": c.source_rank, "needs_confirm": c.needs_confirm, "backend": c.backend,
                       "correct_ms": c.timing.ms, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                done[r["path"]] = out
        print(f"corrected {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    return done


# ------------------------------------------------------------------ metrics


def _units(ref: str, lang: str) -> tuple[int, int]:
    n = normalize(ref, lang)
    return len(n.split()), len(n)


def corpus(rates: list[float], weights: list[int]) -> float:
    w = np.asarray(weights, dtype=float)
    return float(np.dot(rates, w) / w.sum()) if w.sum() else float("nan")


def pct(x: float | None) -> str:
    return "pending" if x is None else f"{100 * x:.1f}"


def summarise(recs: list[dict], corr: dict[str, dict] | None) -> dict:
    lang = recs[0]["lang"]
    W, C = zip(*(_units(r["reference"], lang) for r in recs))
    top = [r["hypotheses"][0][0] if r["hypotheses"] else "" for r in recs]
    hyps = [[h[0] for h in r["hypotheses"]] or [""] for r in recs]
    out = {
        "n": len(recs),
        "ref_words": int(sum(W)), "ref_chars": int(sum(C)),
        "top1_wer": corpus([wer(r["reference"], t, lang) for r, t in zip(recs, top)], W),
        "top1_cer": corpus([cer(r["reference"], t, lang) for r, t in zip(recs, top)], C),
        "oracle_wer": corpus([oracle(h, r["reference"], "wer", lang) for r, h in zip(recs, hyps)], W),
        "oracle_cer": corpus([oracle(h, r["reference"], "cer", lang) for r, h in zip(recs, hyps)], C),
        "corrected_wer": None, "corrected_cer": None,
        "empty_top1": sum(1 for t in top if not normalize(t, lang)),
        "empty_all": sum(1 for h in hyps if not any(normalize(x, lang) for x in h)),
        "mean_utt_top1_wer": float(np.mean([wer(r["reference"], t, lang) for r, t in zip(recs, top)])),
        "asr_ms_p50": float(np.percentile([r["asr_ms"] for r in recs], 50)),
        "asr_ms_p95": float(np.percentile([r["asr_ms"] for r in recs], 95)),
        "audio_s_mean": float(np.mean([r["audio_s"] for r in recs])),
        "model_ids": sorted({r["model_id"] for r in recs}),
    }
    if corr is not None and all(r["path"] in corr for r in recs):
        cs = [corr[r["path"]]["sentence"] for r in recs]
        out["corrected_wer"] = corpus([wer(r["reference"], s, lang) for r, s in zip(recs, cs)], W)
        out["corrected_cer"] = corpus([cer(r["reference"], s, lang) for r, s in zip(recs, cs)], C)
        cr = [corr[r["path"]] for r in recs]
        out["correct_modes"] = {m: sum(1 for c in cr if c["mode"] == m) for m in ("select", "edit", "fallback_top1")}
        out["needs_confirm"] = sum(1 for c in cr if c["needs_confirm"])
        out["correct_ms_p50"] = float(np.percentile([c["correct_ms"] for c in cr], 50))
        out["correct_ms_p95"] = float(np.percentile([c["correct_ms"] for c in cr], 95))
    return out


# ------------------------------------------------------------------ other milestones

LOGS = ROOT / "logs"


def load_voice() -> dict | None:
    """M3 voice similarity. Prefers logs/voice_recheck.json (eval.voice_check recomputes every
    score from the WAVs); falls back to means over logs/tts_eval.json rows (not re-checked)."""
    rc, src = LOGS / "voice_recheck.json", LOGS / "tts_eval.json"
    if rc.exists():
        d = json.loads(rc.read_text(encoding="utf-8"))
        return {"own_mean": d["own_mean"], "impostor_mean": d["impostor_mean"], "real_vs_real": d["real_vs_real"],
                "n": d["n"], "own_min": d["own_min"], "own_gt_impostor": d["own_gt_impostor"],
                "rechecked": True, "max_abs_diff_vs_logged": d["max_abs_diff_vs_logged"],
                "source": "logs/voice_recheck.json (recomputed from logs/tts_eval.json WAVs)"}
    if src.exists():
        d = json.loads(src.read_text(encoding="utf-8"))
        rows = d.get("rows", [])
        if rows:
            return {"own_mean": float(np.mean([r["sim_own"] for r in rows])),
                    "impostor_mean": float(np.mean([r["sim_impostor"] for r in rows])),
                    "real_vs_real": d.get("sanity_real_ref_vs_real_other"), "n": len(rows),
                    "rechecked": False, "source": "logs/tts_eval.json (rows, not re-checked)"}
    return None


def load_latency() -> tuple[list[dict], str]:
    """End-to-end API timings (speech requests only) if available, else per-stage records
    from logs/timings.jsonl (mixed runs, no 'total')."""
    def rows_from(d: dict[str, list[float]]) -> list[dict]:
        order = ["vad", "decode", "asr", "correct", "tts", "total"]
        return [{"stage": s, "p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)), "n": len(v)}
                for s, v in sorted(d.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99) if v]

    api = LOGS / "api_timings.jsonl"
    if api.exists():
        d: dict[str, list[float]] = defaultdict(list)
        for line in api.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("speech") is False:
                continue
            for s, ms in (r.get("timings") or {}).items():
                d[s].append(float(ms))
        if d:
            return rows_from(d), "logs/api_timings.jsonl (end-to-end API requests with speech)"
    t = LOGS / "timings.jsonl"
    if t.exists():
        d = defaultdict(list)
        for line in t.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("stage") in ("vad", "asr", "correct", "tts", "total"):
                    d[r["stage"]].append(float(r["ms"]))
        if d:
            return rows_from(d), ("logs/timings.jsonl (per-stage records pooled over all runs so far: benchmarks, "
                                  "synthetic eval, smoke tests; not end-to-end, GPU shared)")
    return [], "none"


def _torgo_rows(d) -> dict[str, dict]:
    """Accepts {"speakers": {spk: {...}}}, {spk: {...}}, or a list of {"speaker": ...} rows."""
    if isinstance(d, dict) and "speakers" in d:
        d = d["speakers"]
    if isinstance(d, dict) and "rows" in d:
        d = d["rows"]
    if isinstance(d, list):
        return {str(r["speaker"]): r for r in d if isinstance(r, dict) and "speaker" in r}
    if isinstance(d, dict):
        return {k: v for k, v in d.items() if isinstance(v, dict) and ("wer" in v or "cer" in v)}
    return {}


def load_torgo() -> list[dict]:
    b, l = LOGS / "torgo_baseline.json", LOGS / "torgo_lora.json"
    if not (b.exists() and l.exists()):
        return []
    base = _torgo_rows(json.loads(b.read_text(encoding="utf-8")))
    lora = _torgo_rows(json.loads(l.read_text(encoding="utf-8")))
    out = []
    for spk in sorted(set(base) & set(lora)):
        bb, ll = base[spk], lora[spk]
        out.append({"speaker": spk, "n_test": ll.get("n_test", ll.get("n", bb.get("n_test", bb.get("n")))),
                    "base_wer": bb.get("wer"), "lora_wer": ll.get("wer"),
                    "base_cer": bb.get("cer"), "lora_cer": ll.get("cer")})
    return out


# ------------------------------------------------------------------ report


def write_md(results: dict) -> None:
    m = results["meta"]
    L: list[str] = [
        "# Ankahi evaluation results",
        "",
        f"> **{HEADER}.**",
        "> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded",
        "> conditions are signal-processing simulations, not recordings of people with speech impairments.",
        "> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for",
        "> dysarthric, post-stroke or whispering users. Real clips will replace this section.",
        "",
        f"Generated {m['generated']} by `uv run python -m eval.run_all` from `{m['cache']}`.",
        f"Clips: {m['n_clips']} ({m['n_source']} FLEURS utterances x {len(CONDITIONS)} conditions). "
        f"Corrector: {m['corrector']}.",
        "",
    ]
    # Sign-off is written by a separate reviewer agent; embedded verbatim, never edited here.
    signoff = ROOT / "docs" / "reviews" / "signoff.md"
    if signoff.exists():
        L += ["## Milestone sign-off (evaluator)", "", signoff.read_text(encoding="utf-8").rstrip("\n"), ""]
    L += [
        "## 1. Synthetic set: ASR top-1 vs oracle n-best vs LLM-corrected",
        "",
        "Rates in %, corpus-level (sum of errors / sum of reference words or characters), lower is better.",
        "Oracle = best of the 5 hypotheses per clip, chosen with the reference: an upper bound on what",
        "re-ranking/selection could reach, not an achievable system number.",
        "Normalisation (`ankahi.asr.metrics.normalize`): NFC, lowercase, punctuation removed, Hindi nukta",
        "stripped, no transliteration. CER counts characters of the normalised text including spaces.",
        "",
        "Conditions: `clean` (FLEURS as-is); `noisy_lowpass` (4th-order Butterworth LP 2.5 kHz + pink",
        "noise, 5 dB SNR); `slow_slurred` (time-stretch 0.75x + LP 1.8 kHz, a crude dysarthria proxy with no",
        "pitch flattening); `whisper` (spectral envelope x random-phase noise excitation, HP 300 Hz);",
        "`severe` (whisper + white noise 10 dB SNR + 0.85x speed). SNR is relative to whole-clip power.",
        "",
    ]
    for lang in LANGS:
        rows = [r for r in results["asr"] if r["lang"] == lang]
        if not rows:
            continue
        L += [f"### {lang} (model: {', '.join(rows[0]['model_ids'])})", "",
              "| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            L.append(f"| {r['condition']} | {r['n']} | {r['ref_words']} | {pct(r['top1_wer'])} | {pct(r['oracle_wer'])} | "
                     f"{pct(r['corrected_wer'])} | {pct(r['top1_cer'])} | {pct(r['oracle_cer'])} | "
                     f"{pct(r['corrected_cer'])} | {r['empty_top1']} |")
        L.append("")
    L += [
        "N = 25 utterances per cell, so differences of a few points between cells are within noise.",
        "",
    ]
    if any("correct_modes" in r for r in results["asr"]):
        L += ["### Correction behaviour (ankahi.correct, Ollama, history=[], vocab=[]; reference never passed)", "",
              "| lang | condition | select | edit | fallback_top1 | needs_confirm | correct p50 ms | correct p95 ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in results["asr"]:
            if "correct_modes" in r:
                cm = r["correct_modes"]
                L.append(f"| {r['lang']} | {r['condition']} | {cm['select']} | {cm['edit']} | {cm['fallback_top1']} | "
                         f"{r['needs_confirm']} | {r['correct_ms_p50']:.0f} | {r['correct_ms_p95']:.0f} |")
        L += ["", "Correction latency measured with the GPU shared with other jobs.", ""]
    L += [
        "## 2. ASR latency (synthetic set)",
        "",
        "Wall time of the timed `asr` block per clip (model load excluded), RTX GPU **shared with other",
        "agents' jobs (TTS, LLM) during this run**, so these are pessimistic and noisy.",
        "",
        "| lang | condition | N | mean audio s | p50 ms | p95 ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results["asr"]:
        L.append(f"| {r['lang']} | {r['condition']} | {r['n']} | {r['audio_s_mean']:.1f} | "
                 f"{r['asr_ms_p50']:.0f} | {r['asr_ms_p95']:.0f} |")
    L += [""]
    for lang, v in results["latency_by_lang"].items():
        L.append(f"- {lang}: N={v['n']}, p50 {v['p50']:.0f} ms, p95 {v['p95']:.0f} ms")
    L += [
        "",
        "## 3. Real user clips (eval/manifest.csv)",
        "",
        "pending: top-1 / oracle / corrected WER+CER per language and condition on the user's own recordings.",
        "",
        "## 4. TORGO: WER before vs after per-user LoRA",
        "",
    ]
    if results["torgo"]:
        L += ["Real dysarthric speech (TORGO). Rates in %.", "",
              "| speaker | N test | base WER | LoRA WER | base CER | LoRA CER |", "|---|---:|---:|---:|---:|---:|"]
        f = lambda x: "n/a" if x is None else f"{100 * x:.1f}"  # noqa: E731
        for r in results["torgo"]:
            L.append(f"| {r['speaker']} | {r['n_test']} | {f(r['base_wer'])} | {f(r['lora_wer'])} | "
                     f"{f(r['base_cer'])} | {f(r['lora_cer'])} |")
    else:
        L.append("pending (logs/torgo_baseline.json and logs/torgo_lora.json not both present).")
    L += ["", "## 5. Voice: ECAPA speaker similarity (reference vs synthesised)", ""]
    v = results["voice"]
    if v:
        L += [
            "XTTS v2 cloning of two **public test voices** (LJSpeech en, FLEURS hi), not the user's voice.",
            "Cosine similarity of speechbrain ECAPA embeddings (-1..1, higher = more similar speaker).",
            "",
            "| comparison | value |", "|---|---:|",
            f"| synthetic vs own reference (mean, N={v['n']}) | {v['own_mean']:.3f} |",
            f"| synthetic vs other speaker's reference (mean, N={v['n']}) | {v['impostor_mean']:.3f} |",
            f"| real reference A vs real reference B | {v['real_vs_real']:.3f} |",
            "",
            f"Source: {v['source']}."
            + (f" All {v['n']} scores recomputed independently; max |diff| vs logged = {v['max_abs_diff_vs_logged']}."
               f" Own > impostor in {v['own_gt_impostor']}/{v['n']}; lowest own score {v['own_min']:.3f}"
               "." if v.get("rechecked") else ""),
            f"N = {v['n']} synthesised sentences from 2 voices: indicative only. No same-speaker real-vs-real",
            "baseline (a second real clip of the same speaker) is available, so the own-reference score cannot yet be placed on a",
            "scale of 'how close to the real person'.",
        ]
    else:
        L.append("pending")
    L += ["", "## 6. Latency per stage vs 3 s budget", ""]
    if results["latency"]:
        L += [f"Source: {results['meta']['latency_source']}.", "",
              "| stage | N | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
        for r in results["latency"]:
            L.append(f"| {r['stage']} | {r['n']} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |")
        if not any(r["stage"] == "total" for r in results["latency"]):
            L += ["", "No end-to-end `total` measurements yet, so the 3 s budget cannot be checked; stage",
                  "numbers above are pooled across heterogeneous runs."]
    else:
        L.append("pending (VAD, ASR, correction, TTS, total; p50/p95).")
    L += [
        "",
        "## Attribution",
        "",
        "Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip",
        "ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split",
        "stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are",
        "very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`",
        "(levels in `logs/synth_levels.csv`).",
        "",
    ]
    OUT_MD.parent.mkdir(exist_ok=True)
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    manifest = load_manifest()
    cache = load_cache()
    missing = [r["path"] for r in manifest if r["path"] not in cache]
    recs = [cache[r["path"]] for r in manifest if r["path"] in cache]
    correct, status = corrector_status()
    corr = run_corrections(correct, recs) if correct else None

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in recs:
        groups[(r["lang"], r["condition"])].append(r)
    asr = []
    for lang in LANGS:
        for c in CONDITIONS:
            if groups.get((lang, c)):
                asr.append({"lang": lang, "condition": c, **summarise(groups[(lang, c)], corr)})
    lat = {}
    for lang in LANGS:
        ms = [r["asr_ms"] for r in recs if r["lang"] == lang]
        if ms:
            lat[lang] = {"n": len(ms), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}
    results = {
        "meta": {
            "label": HEADER, "synthetic": True, "preliminary": True,
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "manifest": MANIFEST.relative_to(ROOT).as_posix(), "cache": CACHE.relative_to(ROOT).as_posix(),
            "n_clips": len(recs), "n_missing": len(missing), "n_source": len({r["speaker"] for r in recs}),
            "conditions": list(CONDITIONS), "n_best": 5, "corrector": status,
            "aggregation": "corpus-level (per-clip rate weighted by normalised reference words/chars)",
        },
        "asr": asr,
        "latency_by_lang": lat,
    }
    results["voice"] = load_voice()
    results["latency"], results["meta"]["latency_source"] = load_latency()
    results["torgo"] = load_torgo()
    results["pending"] = ["real_clips"] + [k for k, v in (("torgo_lora", results["torgo"]), ("voice_similarity",
                          results["voice"]), ("latency", results["latency"])) if not v]
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(results)
    print(f"{len(recs)} clips ({len(missing)} missing from cache); corrector: {status}")
    for r in asr:
        print(f"{r['lang']} {r['condition']:<14} N={r['n']:>2} top1 WER {pct(r['top1_wer']):>6} oracle {pct(r['oracle_wer']):>6} "
              f"| CER {pct(r['top1_cer']):>6} oracle {pct(r['oracle_cer']):>6} | empty {r['empty_top1']}")


if __name__ == "__main__":
    main()
