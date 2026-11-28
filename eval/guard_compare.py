"""Pre-guard vs guarded comparison tables (commit ea50ccf: ASR repetition/length guard).

Pure aggregation: the pre-guard caches were archived to logs/pre_guard/ (copies of the caches
written before the guard existed) and the active caches in logs/ were regenerated with the
guarded decoder. Same normalisation and corpus-level weighting as the main tables (the
`summarise` function of eval.run_all is passed in, so there is one definition).
"""

from __future__ import annotations

import json
from pathlib import Path

from ankahi.asr.metrics import cer, normalize, wer
from eval import baseline_report as br
from eval import baselines
from eval import cache_nbest as cn
from eval import cache_real, real_report
from eval.degrade import CONDITIONS

ROOT = cn.ROOT
PRE = ROOT / "logs" / "pre_guard"
LOGS = ROOT / "logs"
p = br.pct
KEYS = ("top1_wer", "top1_cer", "oracle_wer", "oracle_cer", "corrected_wer", "corrected_cer", "asr_ms_p50", "asr_ms_p95")


def _top(r: dict) -> str:
    return r["hypotheses"][0][0] if r["hypotheses"] else ""


def _cells(cells: dict, corr_pre: dict, corr_new: dict, pre: dict, new: dict, summarise, keys) -> list[dict]:
    out = []
    for key in keys:
        paths = cells.get(key) or []
        if not paths or not all(x in pre and x in new for x in paths):
            continue
        a, b = [pre[x] for x in paths], [new[x] for x in paths]
        sa, sb = summarise(a, corr_pre), summarise(b, corr_new)
        lang = a[0]["lang"]
        out.append({"lang": lang, "condition": key[1], "n": len(a),
                    "changed_top1_clips": sum(1 for x, y in zip(a, b) if _top(x) != _top(y)),
                    "pre": {k: sa.get(k) for k in KEYS}, "post": {k: sb.get(k) for k in KEYS},
                    "loops_pre": sum(real_report.is_loop(r["reference"], _top(r), lang) for r in a),
                    "loops_post": sum(real_report.is_loop(r["reference"], _top(r), lang) for r in b)})
    return out


def _wl_cell(paths: list[str], wpre: dict, wnew: dict, nb: dict) -> dict | None:
    if not all(x in wpre and x in wnew and wpre[x]["hypotheses"] is not None and wnew[x]["hypotheses"] is not None for x in paths):
        return None
    refs = [nb[x]["reference"] for x in paths]
    W = [len(normalize(r, "hi").split()) for r in refs]
    C = [len(normalize(r, "hi")) for r in refs]
    out = {}
    for tag, d in (("pre", wpre), ("post", wnew)):
        hy = [d[x]["hypotheses"][0][0] if d[x]["hypotheses"] else "" for x in paths]
        out[tag] = {"top1_wer": br.corpus([wer(r, h, "hi") for r, h in zip(refs, hy)], W),
                    "top1_cer": br.corpus([cer(r, h, "hi") for r, h in zip(refs, hy)], C),
                    "loops": sum(real_report.is_loop(r, h, "hi") for r, h in zip(refs, hy))}
    return out


def _with_whisper(rows: list[dict], cells: dict, wpre: dict, wnew: dict, nb: dict) -> list[dict]:
    for r in rows:
        if r["lang"] == "hi":
            r["whisper_large"] = _wl_cell(cells[(r["lang"], r["condition"])], wpre, wnew, nb)
    return rows


def real(summarise) -> list[dict]:
    pre, new = cn.load_cache(PRE / "real_nbest.jsonl"), cn.load_cache(cache_real.NBEST)
    cpre, cnew = cn.load_cache(PRE / "real_corrected.jsonl"), cn.load_cache(cache_real.CORR)
    cells: dict = {}
    for r in cache_real.manifest():
        cells.setdefault((r["lang"], r["condition"]), []).append(r["path"])
    keys = [(lg, c) for lg in ("hi", "en") for c in cache_real.ORDER]
    rows = _cells(cells, cpre, cnew, pre, new, summarise, keys)
    return _with_whisper(rows, cells, baselines.load_jsonl(PRE / "real_whisper_large_hi.jsonl"),
                         baselines.load_jsonl(LOGS / "real_whisper_large_hi.jsonl"), new)


def synth(summarise, manifest: list[dict]) -> list[dict]:
    pre, new = cn.load_cache(PRE / "synth_nbest.jsonl"), cn.load_cache()
    cpre, cnew = cn.load_cache(PRE / "synth_corrected.jsonl"), cn.load_cache(LOGS / "synth_corrected.jsonl")
    cells: dict = {}
    for r in manifest:
        cells.setdefault((r["lang"], r["condition"]), []).append(r["path"])
    keys = [(lg, c) for lg in ("hi", "en", "ta") for c in CONDITIONS]
    rows = _cells(cells, cpre, cnew, pre, new, summarise, keys)
    return _with_whisper(rows, cells, baselines.load_jsonl(PRE / "synth_whisper_large_hi.jsonl"),
                         baselines.load_jsonl(LOGS / "synth_whisper_large_hi.jsonl"), new)


def torgo() -> list[dict]:
    a, b = PRE / "torgo_audit.json", LOGS / "torgo_audit.json"
    if not (a.exists() and b.exists()):
        return []
    pre = json.loads(a.read_text(encoding="utf-8"))["results"]
    new = json.loads(b.read_text(encoding="utf-8"))["results"]
    out = []
    for name in new:
        if name not in pre:
            continue
        u0, u1 = pre[name]["buckets"]["unseen"], new[name]["buckets"]["unseen"]
        row = {"adapter": name, "n": u1["n"], "n_pre": u0["n"]}
        for tag, src in (("pre", u0), ("post", u1)):
            for who in ("base", "lora"):
                for m in ("wer", "cer", "halluc_length_n", "exact", "mean_utt_wer_cap1"):
                    row[f"{who}_{tag}_{m}"] = src[who][m]
        out.append(row)
    return out


# ------------------------------------------------------------------ markdown


def table(rows: list[dict]) -> list[str]:
    hi = any(r["lang"] == "hi" for r in rows)
    L = ["| lang | condition | N | clips whose top-1 changed | top-1 WER pre -> guarded | top-1 CER pre -> guarded | "
         "best-of-5 WER pre -> guarded | corrected WER pre -> guarded | top-1 loop clips pre -> guarded |"
         + (" Whisper large-v3 top-1 WER pre -> guarded (loop clips) |" if hi else ""),
         "|---|---|---:|---:|---|---|---|---|---|" + ("---|" if hi else "")]
    for r in rows:
        a, b = r["pre"], r["post"]
        s = (f"| {r['lang']} | {r['condition']} | {r['n']} | {r['changed_top1_clips']} | {p(a['top1_wer'])} -> {p(b['top1_wer'])} | "
             f"{p(a['top1_cer'])} -> {p(b['top1_cer'])} | {p(a['oracle_wer'])} -> {p(b['oracle_wer'])} | "
             f"{p(a['corrected_wer'])} -> {p(b['corrected_wer'])} | {r['loops_pre']} -> {r['loops_post']} |")
        if hi:
            w = r.get("whisper_large")
            s += (f" {p(w['pre']['top1_wer'])} -> {p(w['post']['top1_wer'])} ({w['pre']['loops']} -> {w['post']['loops']}) |"
                  if w else " - |")
        L.append(s)
    return L


def torgo_table(rows: list[dict]) -> list[str]:
    L = ["| adapter | N (unseen) | base WER pre -> guarded | LoRA WER pre -> guarded | base CER pre -> guarded | LoRA CER pre -> guarded | "
         "base loop clips pre -> guarded | LoRA loop clips pre -> guarded | base exact match pre -> guarded | LoRA exact match pre -> guarded |",
         "|---|---:|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['adapter']} | {r['n']} | {p(r['base_pre_wer'])} -> {p(r['base_post_wer'])} | {p(r['lora_pre_wer'])} -> {p(r['lora_post_wer'])} | "
                 f"{p(r['base_pre_cer'])} -> {p(r['base_post_cer'])} | {p(r['lora_pre_cer'])} -> {p(r['lora_post_cer'])} | "
                 f"{r['base_pre_halluc_length_n']} -> {r['base_post_halluc_length_n']} | {r['lora_pre_halluc_length_n']} -> {r['lora_post_halluc_length_n']} | "
                 f"{p(r['base_pre_exact'])} -> {p(r['base_post_exact'])} | {p(r['lora_pre_exact'])} -> {p(r['lora_post_exact'])} |")
    return L
