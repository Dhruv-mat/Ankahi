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
from eval import baseline_report as br
from eval import guard_compare as gc
from eval import loop_scan
from eval import corrector_cmp, synthds
from eval import baselines, cache_real, real_report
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


def _pre_guard_audit() -> dict:
    f = LOGS / "pre_guard" / "torgo_audit.json"
    return json.loads(f.read_text(encoding="utf-8"))["results"] if f.exists() else {}


def _audit_row(name: str, r: dict) -> dict:
    """One TORGO row from logs/torgo_audit.json. base_wer/lora_wer = UNSEEN-prompt bucket only."""
    bk = r["buckets"]
    u, seen = bk.get("unseen", {"n": 0}), bk.get("seen", {"n": 0})
    row = {"speaker": name, "source_speaker": r["speaker"], "severity": r["severity"],
           "n_test": bk["all"]["n"], "n_test_unseen": u["n"], "n_test_seen": seen["n"],
           "use_adapter": r["adapter_meta"]["use_adapter"], "train_minutes": r["adapter_meta"]["train_minutes"]}
    for who in ("base", "lora"):
        s = u.get(who, {})
        row[f"{who}_wer"], row[f"{who}_cer"] = s.get("wer"), s.get("cer")
        for f in ("S", "D", "I", "insertion_share", "halluc_n", "halluc_share", "halluc_length_n",
                  "mean_utt_wer_cap1", "exact", "cer_excl_char_loops", "char_loop_n", "wer_numerals_spelled"):
            row[f"{who}_{f}"] = s.get(f)
        row[f"{who}_guard_wer"] = u.get(f"{who}_guard", {}).get("wer")
        sn = seen.get(who, {}) if seen.get("n") else {}
        row[f"seen_{who}_wer"], row[f"seen_{who}_cer"] = sn.get("wer"), sn.get("cer")
    pre = _pre_guard_audit().get(name, {}).get("buckets", {}).get("unseen")
    if pre and pre.get("n"):
        for who in ("base", "lora"):
            row[f"{who}_preguard_wer"], row[f"{who}_preguard_cer"] = pre[who]["wer"], pre[who]["cer"]
            row[f"{who}_preguard_posthoc_cap_wer"] = pre[f"{who}_guard"]["wer"]
            row[f"{who}_preguard_halluc_length_n"] = pre[who]["halluc_length_n"]
            row[f"{who}_preguard_insertion_share"] = pre[who]["insertion_share"]
    # post-hoc cap applied on top of the already guarded decode (sanity: should change ~nothing)
    for sub in ("unseen_single", "unseen_multi"):
        b = bk.get(sub, {"n": 0})
        row[f"{sub}_n"] = b["n"]
        if b["n"]:
            row[f"{sub}_base_wer"], row[f"{sub}_lora_wer"] = b["base"]["wer"], b["lora"]["wer"]
            row[f"{sub}_base_cer"], row[f"{sub}_lora_cer"] = b["base"]["cer"], b["lora"]["cer"]
    return row


def load_torgo() -> list[dict]:
    a = LOGS / "torgo_audit.json"
    if a.exists():
        d = json.loads(a.read_text(encoding="utf-8"))
        return [_audit_row(n, r) for n, r in d["results"].items()]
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
                    "base_cer": bb.get("cer"), "lora_cer": ll.get("cer"),
                    "unaudited": True})
    return out


def load_torgo_audit() -> dict | None:
    a = LOGS / "torgo_audit.json"
    return json.loads(a.read_text(encoding="utf-8")) if a.exists() else None


# ------------------------------------------------------------------ report


def torgo_md(results: dict) -> list[str]:
    rows, au = results["torgo"], results.get("torgo_audit")
    if not rows:
        return ["pending (logs/torgo_baseline.json and logs/torgo_lora.json not both present)."]
    f = lambda x: "n/a" if x is None else f"{100 * x:.1f}"  # noqa: E731
    if not au:
        return ["Real dysarthric speech (TORGO), NOT audited (logs/torgo_audit.json missing). Rates in %.", "",
                "| speaker | N test | base WER | LoRA WER | base CER | LoRA CER |", "|---|---:|---:|---:|---:|---:|"] + [
            f"| {r['speaker']} | {r['n_test']} | {f(r['base_wer'])} | {f(r['lora_wer'])} | {f(r['base_cer'])} | {f(r['lora_cer'])} |"
            for r in rows]
    leak = au["leakage"]
    L = ["Real dysarthric speech (TORGO, Rudzicz et al. 2012, academic licence), not simulated. Rates in %, corpus-level",
         "(total edits / total reference words or characters). Independent audit: `eval/torgo_audit.py` -> `logs/torgo_audit.json`.",
         f"Decoding for base and LoRA is identical: {au['decode']}.", "",
         "**Headline = prompts never seen in the speaker's training/validation data (`unseen`).** The per-speaker split is by",
         "unique normalised prompt text, so every test prompt is unseen (the `seen` bucket is empty: N = 0 for all adapters).",
         "", "### 4a. Headline: unseen-prompt WER/CER, base vs LoRA", "",
         "| adapter (speaker, severity) | train min | N test (unseen) | base WER | LoRA WER | base CER | LoRA CER | N single-word | base / LoRA WER single | N multi-word | base / LoRA WER multi |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['speaker']} ({r.get('source_speaker', r['speaker'])}, {r.get('severity', '')}) | {r.get('train_minutes', '')} | "
                 f"{r['n_test_unseen']} | {f(r['base_wer'])} | {f(r['lora_wer'])} | {f(r['base_cer'])} | {f(r['lora_cer'])} | "
                 f"{r.get('unseen_single_n', 0)} | {f(r.get('unseen_single_base_wer'))} / {f(r.get('unseen_single_lora_wer'))} | "
                 f"{r.get('unseen_multi_n', 0)} | {f(r.get('unseen_multi_base_wer'))} / {f(r.get('unseen_multi_lora_wer'))} |")
    bits = "; ".join(f"{r['speaker']} {f(r.get('base_preguard_wer'))} -> {f(r['base_wer'])} %" for r in rows if r.get("base_preguard_wer") is not None)
    L += ["", "**Base column = the guarded decoder** (repetition/length guard, commit ea50ccf: duration-aware token cap + collapse of repeated "
          "phrases; no LoRA involved). It is the production base path, so the earlier post-hoc length-cap estimate is no longer a separate "
          "column. Base corpus WER pre-guard -> guarded: " + (bits or "n/a") + ". Section 4e has the full pre-guard vs guarded comparison.", "",
          "| adapter | base capped utt-WER | LoRA capped utt-WER | base exact match | LoRA exact match | base CER excl. char loops (N dropped) | LoRA CER excl. char loops (N dropped) | base insertion share of errors | pre-guard base WER | pre-guard base WER + post-hoc cap (earlier estimate)* |",
          "|---|---:|---:|---:|---:|---|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['speaker']} | {f(r['base_mean_utt_wer_cap1'])} | {f(r['lora_mean_utt_wer_cap1'])} | {f(r['base_exact'])} | {f(r['lora_exact'])} | "
                 f"{f(r['base_cer_excl_char_loops'])} ({r['base_char_loop_n']}) | {f(r['lora_cer_excl_char_loops'])} ({r['lora_char_loop_n']}) | "
                 f"{f(r['base_insertion_share'])} % | {f(r.get('base_preguard_wer'))} | {f(r.get('base_preguard_posthoc_cap_wer'))} |")
    f5 = next((r for r in rows if r["speaker"] == "F03_5min"), None)
    L += ["", "\\* the post-hoc estimate: the pre-guard decode with each hypothesis cut to ceil(3 x clip seconds) + 2 words and 20 x seconds + 10 characters "
          "(`guard()` in `eval/torgo_audit.py`). Kept for continuity with the earlier report; the real guarded decoder replaces it.",
          "Char-loop = hypothesis longer than 10 x reference chars + 20 (catches spaceless loops such as `goatgoat...`, which jiwer counts as one word, "
          "and which the word-level collapse of the guard cannot see).",
          (("F03_5min: LoRA CER " + f(f5["lora_cer"]) + " %; " + str(f5["lora_char_loop_n"]) + " of " + str(f5["n_test_unseen"])
            + " test clips are spaceless char-level loops (pre-guard: `no` decoded as a ~900-char `goatgoat...`); excluding them the CER is "
            + f(f5["lora_cer_excl_char_loops"]) + " %.") if f5 and f5["lora_char_loop_n"] else
           ("F03_5min: no spaceless char-level loops remain in the guarded decode (LoRA CER " + f(f5["lora_cer"]) + " %; pre-guard "
            + f(f5.get("lora_preguard_cer")) + " %).") if f5 else ""),
          "Numerals: the fixed metric does not map digits to words; `wer_numerals_spelled` in the audit json gives the WER with digits spelled out "
          "(base " + ", ".join(f"{r['speaker']} {f(r['base_wer_numerals_spelled'])}" for r in rows) + "; LoRA "
          + ", ".join(f"{r['speaker']} {f(r['lora_wer_numerals_spelled'])}" for r in rows) + " %): not material.", ""]
    L += ["### 4b. Error types (unseen prompts, jiwer word alignment) and hallucinations", "",
          "Hallucination = hypothesis has >= 2x the reference words or >= 3 extra words (`length`), or is non-empty and shares no word with the reference",
          "(`any` = union). The no-overlap part also counts ordinary one-word misrecognitions (`sitting` -> `setting`), so `length` is the loop indicator.", "",
          "| adapter | model | N | S | D | I | insertion share of errors | halluc (any) | halluc (length/loop) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        for who, lab in (("base", "base"), ("lora", "LoRA")):
            L.append(f"| {r['speaker']} | {lab} | {r['n_test_unseen']} | {r[who + '_S']} | {r[who + '_D']} | {r[who + '_I']} | {f(r[who + '_insertion_share'])} % | "
                     f"{r[who + '_halluc_n']} ({f(r[who + '_halluc_share'])} %) | {r[who + '_halluc_length_n']} |")
    L += ["", "Five longest base hypotheses relative to the reference (F03 test, guarded decoder; before the guard the worst were 200-444-word loops):", "",
          "| reference | base words | base hypothesis | LoRA (F03) hypothesis |", "|---|---:|---|---|"]
    for w in au["results"]["F03"]["worst_base_halluc"]:
        L.append(f"| {w['ref']} | {w['base_words']} | {w['base_hyp'][:60].replace('|', '/')}... | {w['lora_hyp']} |")
    L += ["", "### 4c. Seen-prompt bucket (NOT generalisation)", "",
          "| adapter | N seen | base WER | LoRA WER |", "|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['speaker']} | {r['n_test_seen']} | {f(r['seen_base_wer'])} | {f(r['seen_lora_wer'])} |")
    L += ["", "The seen bucket is empty by construction: no test prompt appears in train or validation, so there is no seen-prompt number to report.", "",
          "### 4d. Leakage audit", "",
          "| speaker | test utts / prompts | test prompt in train/val (raw / normalised utts) | same file / row / recording id / audio bytes on both sides | array-head pairs split across sides | test prompts with every word in train vocab | test prompts also in other speakers' data |",
          "|---|---|---|---|---|---|---|"]
    for spk, k in leak.items():
        L.append(f"| {spk} | {k['n_test']} / {k['n_test_prompts']} | {k['test_in_train_raw_utts']} / {k['test_in_train_or_val_norm_utts']} | "
                 f"{k['same_path_both_sides']} / {k['same_parquet_row_both_sides']} / {k['same_recording_key_both_sides_(any_mic)']} / {k['identical_audio_bytes_both_sides']} | "
                 f"{k['array_head_pairs_split_across_sides']} | {k['test_prompts_all_words_in_train_vocab']} | {k['test_prompts_found_in_other_speakers_data']} |")
    L += ["", "No text, recording or audio leakage was found. Caveats that remain (not leakage, but limits on what the numbers mean):",
          "- Train and test come from the **same recording sessions and microphones** of one speaker, so the gain is "
          "within-session personalisation, not robustness to a new day or room.",
          "- TORGO prompts are a small closed list, mostly single words (146/194 of F03 and 134/154 of M01 test utterances), shared across speakers "
          "(63-69 test prompts also occur in other speakers' data). Test prompts are unseen but the LoRA also learns the prompt style (short, no punctuation, stop after one word).",
          "- N is small: 2 speakers (+ a 5-minute variant of one), 64-85 distinct test prompts, each recorded on two mics (utterances are not independent). No confidence intervals.",
          "- The adapter fallback rule compares validation WER measured before the guard, which for base was dominated by loops (base val WER 1.86 / 17.75 in `adapter_meta`), so it is nearly always satisfied: a weak safeguard (not re-measured with the guarded base).", ""]
    return L


def write_md(results: dict) -> None:
    m = results["meta"]
    L: list[str] = [
        "# Ankahi evaluation results",
        "",
        f"> **{HEADER}.**",
        "> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded",
        "> conditions are signal-processing simulations, not recordings of people with speech impairments.",
        "> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for",
        "> dysarthric, post-stroke or whispering users. Sections 1-2 are synthetic; section 3 is the author's own",
        "> real recordings (60 clips, one speaker, whisper/slurred acted); section 4 is real dysarthric speech (TORGO).",
        "",
        f"Generated {m['generated']} by `uv run python -m eval.run_all` from `{m['cache']}`.",
        f"Clips: {m['n_clips']} ({m['n_source']} FLEURS utterances x {len(CONDITIONS)} conditions). "
        f"Corrector: {m['corrector']}.",
        "",
    ]
    # Sign-off is written by a separate reviewer agent; embedded verbatim, never edited here.
    signoff = ROOT / "docs" / "reviews" / "signoff.md"
    if signoff.exists():
        L += [signoff.read_text(encoding="utf-8").rstrip("\n"), ""]  # signoff.md carries its own heading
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
    L += ["### 1a. Headline: ours vs baselines (hi, en)", "",
          "Rates in %, shown as WER / CER. `ours` = default pipeline (IndicWhisper for hi, whisper-large-v3-turbo for en),",
          "N-best of 5 (oracle uses the reference), LLM-corrected = Gemma-3-12B via Ollama. The two baselines are top-1 only,",
          "scored with the same normalisation and corpus-level weighting: **Whisper large-v3** (general multilingual, hi only,",
          "`ankahi.asr.transcribe(model=\"large-v3\")`, beam 5) and **Sarvam saaras:v4** (commercial cloud STT, called with the",
          "exact 16 kHz WAV bytes, `language_code` hi-IN / en-IN). Sarvam cells are scored over the clips that returned a",
          "transcript; failed clips are counted in the cell, not dropped silently. Neither baseline sees the",
          "reference; the language code is supplied to both (as for ours).", ""]
    notes = results.get("baseline_notes", {})
    for lang in ("hi", "en"):
        rows = [r for r in results["asr"] if r["lang"] == lang]
        if not rows:
            continue
        L += [f"#### {lang}", ""] + br.headline_table(rows) + [""]
        if notes.get(lang):
            L += [notes[lang], ""]
    sl = results.get("sarvam_latency_synth") or {}
    if sl:
        L += ["Sarvam STT round-trip latency (wall time of one successful HTTP call from this machine, includes upload and",
              "network, excludes retries; sequential calls): " + "; ".join(
                  f"{lg}: N={v['n']}, p50 {v['p50']:.0f} ms, p95 {v['p95']:.0f} ms" for lg, v in sl.items()) + ".", ""]
    L += [f"*Note on Sarvam: {br.SARVAM_CAVEAT}*", ""]
    L += ["### 1b. Detail: ours per language (top-1 / oracle / corrected, WER and CER separately)", ""]
    for lang in LANGS:
        rows = [r for r in results["asr"] if r["lang"] == lang]
        if not rows:
            continue
        L += [f"#### {lang} (model: {', '.join(rows[0]['model_ids'])})", "",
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
    gcs = (results.get("guard_compare") or {}).get("synth")
    if gcs:
        L += ["### 1c. Pre-guard vs guarded decoder (synthetic set)", "",
              "Same 375 clips decoded before the repetition/length guard (commit ea50ccf; archived in `logs/pre_guard/`) and after it "
              "(fresh caches). Rates in %, corpus-level. `clips whose top-1 changed` counts exact top-1 string differences.", ""] + gc.table(gcs) + [""]
        rl = results.get("guard_remaining_loops") or {}
        if rl:
            L += ["Repetition loops that survive the guard (top-1, `eval/loop_scan.py` -> `logs/guard_remaining_loops.json`; repeat = a 1..8-word phrase "
                  "x3 in a row or a spaceless repeated unit covering >= 60 % of the string; overlong = >= 2x reference words or >= 3 extra, which also catches "
                  "short fabricated sentences), pre-guard -> guarded:", "",
                  "| set | repeat loops (ours) | overlong (ours) | repeat loops (Whisper large-v3 hi) | overlong (large-v3 hi) |", "|---|---|---|---|---|"]
            for k in ("synth", "real"):
                a, b, c, d = (rl[k][x] for x in ("pre_guard", "guarded", "whisper_large_pre_guard", "whisper_large_guarded"))
                L.append(f"| {k} (N={b['n']}) | {a['repeat_top1']} -> {b['repeat_top1']} | {a['overlong_top1']} -> {b['overlong_top1']} | "
                         f"{c['repeat_top1']} -> {d['repeat_top1']} (N={d['n']}) | {c['overlong_top1']} -> {d['overlong_top1']} |")
            L.append("")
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
    L += [""]
    if results.get("real_asr"):
        L += real_report.section(results["real_asr"], results["meta"]["real"], results.get("sarvam_latency_real") or {})
        L += corrector_cmp.section(results.get("corrector_cmp") or {}, results.get("patient_pick") or {}, corrector_cmp.RECOMMENDATION)
        gcr = (results.get("guard_compare") or {}).get("real")
        if gcr:
            L += ["### Pre-guard vs guarded decoder (real clips)", "",
                  "Same 60 clips decoded before the repetition/length guard (commit ea50ccf; archived in `logs/pre_guard/`) and after it "
                  "(fresh caches). WER/CER in %, corpus-level; `loop clips` = top-1 with >= 2x the reference words or >= 3 extra words. "
                  "Sarvam is unaffected by the guard and is not repeated here.", ""] + gc.table(gcr) + [""]
    else:
        L += ["## 3. Real recordings (M1/M2)", "",
              "pending: eval/manifest.csv (or its clips under data/clips/) not present. Once it is, `eval.run_all` runs the",
              "n-best, correction and baselines on it automatically (caches logs/real_*.jsonl).", ""]
    L += [
        "## 4. TORGO (M5): WER before vs after per-user LoRA",
        "",
    ]
    L += torgo_md(results)
    gct = (results.get("guard_compare") or {}).get("torgo")
    if gct:
        L += ["", "### 4e. Pre-guard vs guarded decoder (unseen prompts)", "",
              "Pre-guard = decode before commit ea50ccf (max_new_tokens 444, no collapse; archived `logs/pre_guard/torgo_audit.json`); "
              "guarded = the same test clips re-decoded with the guarded decoder (headline tables above). Rates in %.", ""] + gc.torgo_table(gct)
    ab = results.get("ablation")
    if ab:
        from eval import ablation as _ab
        L += ["", "## Ablation: real-only vs synthetic→real LoRA (scored on real TORGO test, unseen prompts)", ""] + _ab.md(ab)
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
    if results.get("synthds"):
        L += [""] + synthds.section(results["synthds"])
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


def baseline_notes(asr: list[dict]) -> dict[str, str]:
    """One plain sentence per language, generated from the numbers (no hand-typed values)."""
    out = {}
    f = lambda x: br.pct(x)  # noqa: E731
    for lang in ("hi", "en"):
        rows = {r["condition"]: r for r in asr if r["lang"] == lang}
        if "clean" not in rows or "severe" not in rows or rows["clean"].get("sarvam_wer") is None:
            continue
        c, v = rows["clean"], rows["severe"]
        parts = [f"{lang}: on synthetic degradation (FLEURS + simulated, N = {c['n']} clips per cell, not real impaired speech) "
                 f"top-1 WER clean to severe is {f(c['top1_wer'])} to {f(v['top1_wer'])} for ours, "]
        if lang == "hi" and c.get("whisper_large_wer") is not None:
            parts.append(f"{f(c['whisper_large_wer'])} to {f(v['whisper_large_wer'])} for Whisper large-v3, ")
        if v.get("sarvam_wer") is not None:
            parts.append(f"and {f(c['sarvam_wer'])} to {f(v['sarvam_wer'])} for Sarvam saaras:v4 (a commercial API, "
                         f"{c['sarvam_failed'] + v['sarvam_failed']} failed calls in these two cells); ")
        parts.append("all are measured on the same synthetic clips, so none of this says how they do on real dysarthric or whispered speech.")
        out[lang] = "".join(parts)
    return out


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
    base_status = {}
    for which in ("synth", "real"):
        base_status[which] = br.run_baselines(which)
    sar = baselines.load_jsonl(baselines.SETS["synth"]["sarvam"])
    wl = baselines.load_jsonl(baselines.SETS["synth"]["whisper"])
    for r in asr:
        if r["lang"] in br.BASE_LANGS:
            rows_ = [x for x in recs if x["lang"] == r["lang"] and x["condition"] == r["condition"]]
            r.update(br.baseline_fields(rows_, sar, wl))
    sar_lat = br.sarvam_latency([r for r in asr if r["lang"] in br.BASE_LANGS])
    sar_r = baselines.load_jsonl(baselines.SETS["real"]["sarvam"])
    wl_r = baselines.load_jsonl(baselines.SETS["real"]["whisper"])
    real = br.real_rows(sar_r, wl_r)
    results = {
        "meta": {
            "label": HEADER, "synthetic": True, "preliminary": True,
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "sarvam_caveat": br.SARVAM_CAVEAT,
            "manifest": MANIFEST.relative_to(ROOT).as_posix(), "cache": CACHE.relative_to(ROOT).as_posix(),
            "n_clips": len(recs), "n_missing": len(missing), "n_source": len({r["speaker"] for r in recs}),
            "conditions": list(CONDITIONS), "n_best": 5, "corrector": status,
            "aggregation": "corpus-level (per-clip rate weighted by normalised reference words/chars)",
        },
        "asr": asr,
        "latency_by_lang": lat,
        "sarvam_latency_synth": sar_lat,
        "real": real,
        "sarvam_latency_real": br.sarvam_latency(real),
        "baseline_status": base_status,
    }
    results["baseline_notes"] = baseline_notes(asr)
    # Real recordings (M1/M2): resumable caches (no-ops when complete), then aggregation.
    real_status = "ok"
    try:
        cache_real.run_nbest()
        cache_real.run_correct()
    except SystemExit as e:
        real_status = f"incomplete: {e}"
    except Exception as e:  # noqa: BLE001
        real_status = f"incomplete: {type(e).__name__}: {e}"
    results["real_asr"] = real_report.build(summarise)
    results["meta"]["real"] = {"label": real_report.LABEL, "n_clips": sum(r["n"] for r in results["real_asr"]),
                               "status": real_status}
    try:  # corrector comparison + patient-pick: scored from logs/corr_cmp_*.jsonl (eval.corrector_cmp run <backend>)
        results.update(corrector_cmp.build())
    except Exception as e:  # noqa: BLE001
        results["corrector_cmp"], results["patient_pick"] = {}, {}
        print(f"corrector_cmp failed: {type(e).__name__}: {e}", flush=True)
    results["guard_compare"] = {}
    for k, fn in (("real", lambda: gc.real(summarise)), ("synth", lambda: gc.synth(summarise, manifest)), ("torgo", gc.torgo)):
        try:
            results["guard_compare"][k] = fn()
        except Exception as e:  # noqa: BLE001
            results["guard_compare"][k] = []
            print(f"guard_compare[{k}] failed: {type(e).__name__}: {e}", flush=True)
    try:
        loop_scan.main()
        results["guard_remaining_loops"] = json.loads(loop_scan.OUT.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        results["guard_remaining_loops"] = {}
        print(f"loop_scan failed: {type(e).__name__}: {e}", flush=True)
    try:  # synthetic stress test: scored from caches only (eval.synthds nbest/correct fill them)
        results["synthds"] = synthds.build()
    except Exception as e:  # noqa: BLE001
        results["synthds"] = {}
        print(f"synthds failed: {type(e).__name__}: {e}", flush=True)
    results["voice"] = load_voice()
    results["latency"], results["meta"]["latency_source"] = load_latency()
    results["torgo"] = load_torgo()
    results["torgo_audit"] = load_torgo_audit()
    try:  # M6 ablation: scored from logs/ablation_hyps.json (decode with `python -m eval.ablation`)
        from eval import ablation as _abl
        results["ablation"] = _abl.build(decode=False)
    except Exception as e:  # noqa: BLE001
        results["ablation"] = {}
        print(f"ablation failed: {type(e).__name__}: {e}", flush=True)
    results["pending"] = ([] if results["real_asr"] else ["real_clips"]) + [k for k, v in (("torgo_lora", results["torgo"]), ("voice_similarity",
                          results["voice"]), ("latency", results["latency"])) if not v]
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(results)
    try:  # quality-bar section (held-out user data): re-rendered from logs/quality_bar.json (heavy run: `python -m eval.quality_bar`)
        from eval import quality_bar as _qb
        _qb.inject()
    except Exception as e:  # noqa: BLE001
        print(f"quality_bar section failed: {type(e).__name__}: {e}", flush=True)
    print(f"{len(recs)} clips ({len(missing)} missing from cache); corrector: {status}")
    for r in asr:
        print(f"{r['lang']} {r['condition']:<14} N={r['n']:>2} top1 WER {pct(r['top1_wer']):>6} oracle {pct(r['oracle_wer']):>6} "
              f"| CER {pct(r['top1_cer']):>6} oracle {pct(r['oracle_cer']):>6} | empty {r['empty_top1']}")


if __name__ == "__main__":
    main()
