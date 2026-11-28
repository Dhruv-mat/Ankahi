"""Aggregation + markdown for the user's real recordings (eval/manifest.csv), M1 + M2 + baselines.

Pure aggregation over logs/real_nbest.jsonl, logs/real_corrected.jsonl, logs/real_sarvam_stt.jsonl
and logs/real_whisper_large_hi.jsonl. Field names match the synthetic `asr` rows in results.json.
Same normalisation, same corpus-level weighting (errors / reference words or characters).

Extra real-clip diagnostics (all computed on the files as recorded, no trimming):
  top1_S/D/I, insertion_share = I / (S + D + I) of the top-1 word alignment (jiwer);
  halluc_length_n = clips whose top-1 has >= 2x the reference words or >= 3 extra words;
  trailing_silence_s_mean = audio after the last 20 ms frame within 25 dB of the clip's loud level
  (level = 95th percentile frame RMS); describes the recordings, not the system;
  corr_improved / corr_worsened / corr_unchanged = per-clip WER of corrected vs top-1.
"""

from __future__ import annotations

import jiwer
import numpy as np
import soundfile as sf

from ankahi.asr.metrics import cer, normalize, wer
from eval import baseline_report as br
from eval import baselines, cache_real
from eval import cache_nbest as cn

ROOT = cache_real.ROOT
CONDS = cache_real.ORDER
LANGS = ("hi", "en")
LABEL = "Real recordings, one speaker (the author) simulating impaired speech; N=10 per cell"


def sdi(ref: str, hyp: str, lang: str) -> tuple[int, int, int]:
    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not r:
        return 0, 0, len(h.split())
    if not h:
        return 0, len(r.split()), 0
    o = jiwer.process_words(r, h)
    return o.substitutions, o.deletions, o.insertions


def is_loop(ref: str, hyp: str, lang: str) -> bool:
    r, h = normalize(ref, lang).split(), normalize(hyp, lang).split()
    return len(h) >= 2 * max(1, len(r)) or (len(h) - len(r)) >= 3


def trailing_silence_s(path: str, db: float = 25.0) -> float:
    a, sr = sf.read(ROOT / path, dtype="float32")
    fr = int(0.02 * sr)
    n = len(a) // fr
    if n == 0:
        return 0.0
    rms = np.sqrt((a[: n * fr].reshape(n, fr) ** 2).mean(axis=1)) + 1e-9
    thr = np.percentile(rms, 95) * 10 ** (-db / 20)
    idx = np.nonzero(rms > thr)[0]
    last = (idx[-1] + 1) * fr / sr if idx.size else 0.0
    return float(len(a) / sr - last)


def load() -> dict:
    return {"nbest": cn.load_cache(cache_real.NBEST), "corr": cn.load_cache(cache_real.CORR),
            "sar": baselines.load_jsonl(baselines.SETS["real"]["sarvam"]),
            "wl": baselines.load_jsonl(baselines.SETS["real"]["whisper"])}


def clip_rows(d: dict, lang: str, cond: str) -> list[dict]:
    return [d["nbest"][r["path"]] for r in cache_real.manifest()
            if r["lang"] == lang and r["condition"] == cond and r["path"] in d["nbest"]]


def build(summarise) -> list[dict]:
    """One row per lang x condition. `summarise` is eval.run_all.summarise (shared definition)."""
    d = load()
    out = []
    for lang in LANGS:
        for cond in CONDS:
            recs = clip_rows(d, lang, cond)
            if not recs:
                continue
            row = {"lang": lang, "condition": cond, **summarise(recs, d["corr"])}
            row.update(br.baseline_fields(recs, d["sar"], d["wl"]))
            top = [r["hypotheses"][0][0] if r["hypotheses"] else "" for r in recs]
            s = [sdi(r["reference"], t, lang) for r, t in zip(recs, top)]
            S, D, I = (sum(x[i] for x in s) for i in range(3))
            row.update({"top1_S": S, "top1_D": D, "top1_I": I,
                        "insertion_share": I / (S + D + I) if S + D + I else 0.0,
                        "clips_with_insertion": sum(1 for x in s if x[2] > 0),
                        "halluc_length_n": sum(is_loop(r["reference"], t, lang) for r, t in zip(recs, top)),
                        "trailing_silence_s_mean": float(np.mean([trailing_silence_s(r["path"]) for r in recs])),
                        "simulated": recs[0]["simulated"] == "yes"})
            # Whisper large-v3 (hi) insertion behaviour on the same clips
            if lang == "hi" and all(r["path"] in d["wl"] for r in recs):
                lt = [d["wl"][r["path"]]["hypotheses"][0][0] if d["wl"][r["path"]]["hypotheses"] else "" for r in recs]
                ls = [sdi(r["reference"], t, lang) for r, t in zip(recs, lt)]
                LS, LD, LI = (sum(x[i] for x in ls) for i in range(3))
                row.update({"whisper_large_S": LS, "whisper_large_D": LD, "whisper_large_I": LI,
                            "whisper_large_insertion_share": LI / (LS + LD + LI) if LS + LD + LI else 0.0,
                            "whisper_large_halluc_length_n": sum(is_loop(r["reference"], t, lang) for r, t in zip(recs, lt))})
            # Same cell with the clips whose top-1 is a loop/hallucination left out (diagnostic only; N shrinks)
            keep = [i for i, (r, t) in enumerate(zip(recs, top)) if not is_loop(r["reference"], t, lang)]
            if keep and len(keep) < len(recs) and all(r["path"] in d["corr"] for r in recs):
                kr = [recs[i] for i in keep]
                W = [len(normalize(r["reference"], lang).split()) for r in kr]
                row["excl_loops_n"] = len(kr)
                row["excl_loops_top1_wer"] = br.corpus([wer(r["reference"], top[i], lang) for r, i in zip(kr, keep)], W)
                row["excl_loops_oracle_wer"] = br.corpus([min(wer(r["reference"], h[0], lang) for h in r["hypotheses"])
                                                          for r in kr], W)
                row["excl_loops_corrected_wer"] = br.corpus([wer(r["reference"], d["corr"][r["path"]]["sentence"], lang)
                                                            for r in kr], W)
            if all(r["path"] in d["corr"] for r in recs):
                tw = [wer(r["reference"], t, lang) for r, t in zip(recs, top)]
                cw = [wer(r["reference"], d["corr"][r["path"]]["sentence"], lang) for r in recs]
                row["corr_improved"] = sum(c < t - 1e-9 for t, c in zip(tw, cw))
                row["corr_worsened"] = sum(c > t + 1e-9 for t, c in zip(tw, cw))
                row["corr_unchanged"] = len(recs) - row["corr_improved"] - row["corr_worsened"]
                row["needs_confirm_rate"] = row["needs_confirm"] / len(recs)
            out.append(row)
    return out


def worst_examples(lang: str, k: int = 3) -> list[dict]:
    d = load()
    items = []
    for cond in CONDS:
        for r in clip_rows(d, lang, cond):
            top = r["hypotheses"][0][0] if r["hypotheses"] else ""
            c = d["corr"].get(r["path"])
            sv = d["sar"].get(r["path"])
            items.append({"path": r["path"], "condition": cond, "reference": r["reference"], "top1": top,
                          "wer": wer(r["reference"], top, lang), "cer": cer(r["reference"], top, lang),
                          "corrected": c["sentence"] if c else None,
                          "needs_confirm": c["needs_confirm"] if c else None,
                          "sarvam": None if not sv or sv.get("error") else sv["text"],
                          "audio_s": r["audio_s"]})
    items.sort(key=lambda x: (x["wer"], x["cer"]), reverse=True)
    return items[:k]


# ------------------------------------------------------------------ markdown

p = br.pct


def _cell(r: dict, k: str) -> str:
    return f"{p(r.get(k + '_wer'))} / {p(r.get(k + '_cer'))}"


def lang_table(rows: list[dict], lang: str) -> list[str]:
    hi = lang == "hi"
    L = ["| condition | N | ours top-1 | ours best-of-5 (oracle) | ours + LLM |" + (" Whisper large-v3 |" if hi else "")
         + " Sarvam saaras:v4 |", "|---|---:|---:|---:|---:|" + ("---:|" if hi else "") + "---:|"]
    for r in rows:
        if r["lang"] != lang:
            continue
        L.append(f"| {r['condition']}{' (simulated)' if r['simulated'] else ''} | {r['n']} | {_cell(r, 'top1')} | "
                 f"{_cell(r, 'oracle')} | {_cell(r, 'corrected')} | "
                 + (f"{_cell(r, 'whisper_large')} | " if hi else "") + f"{br.sarvam_cell(r)} |")
    return L


def sentence(rows: list[dict], lang: str) -> str:
    rs = {r["condition"]: r for r in rows if r["lang"] == lang}
    if not all(c in rs for c in CONDS):
        return ""
    t = {c: rs[c]["top1_wer"] for c in CONDS}
    s = {c: rs[c].get("sarvam_wer") for c in CONDS}
    cw = {c: rs[c]["corrected_wer"] for c in CONDS}
    o = {c: rs[c]["oracle_wer"] for c in CONDS}
    ref_words = sum(rs[c]["ref_words"] for c in CONDS)
    s_str = ", ".join(f"{c} {p(s[c])}" for c in CONDS) if all(v is not None for v in s.values()) else "n/a"
    return (f"{lang}: WER (normal / whisper / slurred) is " + " / ".join(p(t[c]) for c in CONDS)
            + " % for ours top-1, " + " / ".join(p(o[c]) for c in CONDS) + " % best-of-5, "
            + " / ".join(p(cw[c]) for c in CONDS) + " % LLM-corrected, and Sarvam saaras:v4 " + s_str.replace(",", " /") + " %"
            + ((", Whisper large-v3 " + " / ".join(p(rs[c].get("whisper_large_wer")) for c in CONDS) + " %")
               if lang == "hi" else "")
            + f". Each cell is N = 10 clips ({ref_words} reference words over the three cells, so one wrong word is several points) "
              "from one speaker who acted the whisper and slurred conditions, so treat gaps of a few points as noise and "
              "this as a small feasibility check, not evidence about patients.")


def diag_table(rows: list[dict]) -> list[str]:
    L = ["| lang | condition | N | mean audio s | trailing silence s (mean) | top-1 S / D / I | insertion share of word errors | clips with >=1 insertion | top-1 loop/hallucination |",
         "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['lang']} | {r['condition']} | {r['n']} | {r['audio_s_mean']:.1f} | {r['trailing_silence_s_mean']:.1f} | "
                 f"{r['top1_S']} / {r['top1_D']} / {r['top1_I']} | {100 * r['insertion_share']:.0f} % | "
                 f"{r['clips_with_insertion']} | {r['halluc_length_n']} |")
    return L


def outcome_table(rows: list[dict]) -> list[str]:
    L = ["| lang | condition | N | improved | worsened | unchanged | needs_confirm | select / edit / fallback | correct p50 ms | correct p95 ms |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        if "corr_improved" not in r:
            continue
        cm = r["correct_modes"]
        L.append(f"| {r['lang']} | {r['condition']} | {r['n']} | {r['corr_improved']} | {r['corr_worsened']} | {r['corr_unchanged']} | "
                 f"{r['needs_confirm']} ({100 * r['needs_confirm_rate']:.0f} %) | {cm['select']} / {cm['edit']} / {cm['fallback_top1']} | "
                 f"{r['correct_ms_p50']:.0f} | {r['correct_ms_p95']:.0f} |")
    return L


def latency_table() -> list[str]:
    d = load()
    L = ["| lang | stage | N | p50 ms | p95 ms |", "|---|---|---:|---:|---:|"]
    for lang in LANGS:
        recs = [x for c in CONDS for x in clip_rows(d, lang, c)]
        if recs:
            a = [x["asr_ms"] for x in recs]
            L.append(f"| {lang} | ASR n-best (5) | {len(a)} | {np.percentile(a, 50):.0f} | {np.percentile(a, 95):.0f} |")
        cs = [d["corr"][x["path"]]["correct_ms"] for x in recs if x["path"] in d["corr"]]
        if cs:
            L.append(f"| {lang} | LLM correction | {len(cs)} | {np.percentile(cs, 50):.0f} | {np.percentile(cs, 95):.0f} |")
        both = [x["asr_ms"] + d["corr"][x["path"]]["correct_ms"] for x in recs if x["path"] in d["corr"]]
        if both:
            L.append(f"| {lang} | ASR + correction | {len(both)} | {np.percentile(both, 50):.0f} | {np.percentile(both, 95):.0f} |")
    return L


def section(real_asr: list[dict], meta_real: dict, sarvam_lat: dict) -> list[str]:
    L = ["## 3. Real recordings (M1/M2)", "",
         f"> **{meta_real['label']}.** {meta_real['n_clips']} clips = 2 languages x 3 conditions x 10 sentences (`eval/manifest.csv`, "
         "`data/clips/`, scored as recorded, no trimming). `normal` is ordinary speech (not simulated); `whisper` and `slurred` are "
         "**simulated** by the speaker, so they are an acted proxy, not clinical speech. Same prompts in every condition. "
         "Rates in %, WER / CER, corpus-level, lower is better. The corrector never saw the reference or the condition.", "",
         "Columns: `ours top-1` = default pipeline (IndicWhisper hi, whisper-large-v3-turbo en), `ours best-of-5` = oracle over the "
         "5-best chosen with the reference (an upper bound, not a system number), `ours + LLM` = `ankahi.correct` (Gemma-3-12B, "
         "Ollama, history=[], vocab=[]). Baselines are top-1 only, with the language code supplied: Whisper large-v3 (hi only) "
         "and Sarvam saaras:v4 (commercial API).", "",
         f"*Note on Sarvam: {br.SARVAM_CAVEAT}*", ""]
    for lang in LANGS:
        if not any(r["lang"] == lang for r in real_asr):
            continue
        L += [f"### {lang}", ""] + lang_table(real_asr, lang) + ["", sentence(real_asr, lang), ""]
        L += [f"Three worst {lang} clips by ours top-1 WER (all conditions pooled):", "",
              "| clip | reference | ours top-1 | corrected | Sarvam |", "|---|---|---|---|---|"]
        for e in worst_examples(lang):
            cs = (e["corrected"] or "").replace("|", "/")
            if e["needs_confirm"]:
                cs += " (needs_confirm)"
            L.append(f"| {e['path'].removeprefix('data/clips/')} ({e['audio_s']:.1f} s) | {e['reference']} | "
                     f"{e['top1'].replace('|', '/')[:300]} | {cs[:300]} | {(e['sarvam'] or 'n/a').replace('|', '/')[:300]} |")
        L.append("")
    L += ["### Hallucination and insertion check (ours top-1, files as recorded)", "",
          "Many takes run to the recorder cap (~8 s) and the normal takes end with about 2.5 s of silence, where Whisper tends to invent words. "
          "S / D / I = substitutions / deletions / insertions from the jiwer word alignment of the normalised text. "
          "'Loop/hallucination' = top-1 has at least 2x the reference words or at least 3 extra words. "
          "Trailing silence = audio after the last 20 ms frame within 25 dB of the clip's loud level.", ""]
    L += diag_table(real_asr) + [""]
    L += ["The trailing-silence column is only a rough description of the files: the `whisper` takes (and, at a 40 dB "
          "threshold, the slurred ones) have a steady background level close to the speech level, so they read 0.0 s although the "
          "takes also run to ~8 s; it cannot show whether the loops start in silence. Judging from the transcripts, the en slurred loops that the decoder produced before "
          "the guard (`hey hey ...`, `hmm hmm ...`) are triggered by unintelligible vocalisation, not only by silence (Sarvam also returns `Aaye haye haye` for en slurred 003). "
          "With the guard the loop is cut to a one-word stub (`Hey,`, `hmm`): the output is shorter but still wrong, and the stub is no longer flagged `needs_confirm` by the corrector.", ""]
    hi_rows = [r for r in real_asr if r["lang"] == "hi" and "whisper_large_I" in r]
    if hi_rows:
        L += ["Whisper large-v3 (hi, same clips, top-1): " + "; ".join(
            f"{r['condition']} S/D/I {r['whisper_large_S']}/{r['whisper_large_D']}/{r['whisper_large_I']} "
            f"(insertion share {100 * r['whisper_large_insertion_share']:.0f} %, {r['whisper_large_halluc_length_n']} loop clips)"
            for r in hi_rows) + (". Some cells exceed 100 % WER: repetition loops, not recognition errors." if any(r["whisper_large_wer"] > 1 for r in hi_rows)
                                 else ". No cell exceeds 100 % WER with the guard; the 611 / 971 % seen before the guard (whisper / slurred) were repetition loops "
                                      "(`कर दो कर दो ...`), see the pre-guard vs guarded table below."), ""]
    ex = [r for r in real_asr if "excl_loops_n" in r]
    if ex:
        L += ["Same cells with the loop/hallucination clips left out (diagnostic only, N shrinks, WER %): " + "; ".join(
            f"{r['lang']} {r['condition']} N={r['excl_loops_n']}: top-1 {p(r['excl_loops_top1_wer'])}, best-of-5 "
            f"{p(r['excl_loops_oracle_wer'])}, corrected {p(r['excl_loops_corrected_wer'])}" for r in ex) + ".", ""]
    L += ["### Correction outcomes (per clip, WER of corrected vs ours top-1)", ""] + outcome_table(real_asr) + [""]
    L += ["### Latency on real clips (model load excluded; GPU shared with the live backend's Gemma)", ""] + latency_table() + [""]
    if sarvam_lat:
        L += ["Sarvam STT round trip (real clips): " + "; ".join(
            f"{lg}: N={v['n']}, p50 {v['p50']:.0f} ms, p95 {v['p95']:.0f} ms" for lg, v in sarvam_lat.items()) + ".", ""]
    L += ["Budget: 3 s end to end including VAD, TTS and network; only these two stages are shown. The first clip per "
          "language after a model swap can include CUDA warm-up.", ""]
    return L
