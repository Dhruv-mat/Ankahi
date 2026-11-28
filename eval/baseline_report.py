"""Baseline metrics (Sarvam saaras:v4, Whisper large-v3 hi) and their markdown tables.

Pure aggregation over the caches written by eval.baselines; used by eval.run_all.
Same normalisation and corpus-level weighting as the main system columns.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ankahi import config  # noqa: F401  (loads .env for callers that need it)
from ankahi.asr.metrics import cer, normalize, oracle, wer
from eval import baselines

ROOT = baselines.ROOT
BASE_LANGS = baselines.LANGS

SARVAM_CAVEAT = ("Sarvam saaras:v4 is shown as an informal comparison only. Sarvam's Terms of Service (v2.0, §10.5(a)) restrict "
                 "using its outputs to develop, train or test ML systems without written permission; we use Sarvam outputs solely "
                 "to compare against Sarvam itself and never to train, tune or select our models.")


def _units(ref: str, lang: str) -> tuple[int, int]:
    n = normalize(ref, lang)
    return len(n.split()), len(n)


def corpus(rates: list[float], weights: list[int]) -> float:
    w = np.asarray(weights, dtype=float)
    return float(np.dot(rates, w) / w.sum()) if w.sum() else float("nan")


def run_baselines(which: str) -> str:
    """Run (resumably) the baseline step for one set; never abort the report on failure."""
    try:
        return "ok" if baselines.run_set(which) else "skipped (no manifest / no clips on disk)"
    except SystemExit as e:
        return f"incomplete: {e}"
    except Exception as e:  # noqa: BLE001
        return f"incomplete: {type(e).__name__}: {e}"


def baseline_fields(rows: list[dict], sar: dict[str, dict], wl: dict[str, dict]) -> dict:
    """Baseline metrics for the clips `rows` (dicts with path, lang, reference).

    Sarvam: top-1 over clips that returned a transcript; `sarvam_failed` = clips with no result
    (error or not yet cached), `sarvam_n` = clips scored. An empty transcript is a success and
    scores as a full deletion. Whisper large-v3: hi only, top-1 and oracle-of-5."""
    lang = rows[0]["lang"]
    out: dict = {}
    ok = [r for r in rows if r["path"] in sar and not sar[r["path"]].get("error")]
    out["sarvam_n"] = len(ok)
    out["sarvam_failed"] = len(rows) - len(ok)
    out["sarvam_errors"] = sorted({sar[r["path"]]["error"][:80] for r in rows
                                   if r["path"] in sar and sar[r["path"]].get("error")})
    if ok:
        W, C = zip(*(_units(r["reference"], lang) for r in ok))
        hy = [sar[r["path"]]["text"] for r in ok]
        out["sarvam_wer"] = corpus([wer(r["reference"], t, lang) for r, t in zip(ok, hy)], W)
        out["sarvam_cer"] = corpus([cer(r["reference"], t, lang) for r, t in zip(ok, hy)], C)
        out["sarvam_ms"] = [sar[r["path"]]["ms"] for r in ok if sar[r["path"]].get("ms") is not None]
    else:
        out["sarvam_wer"] = out["sarvam_cer"] = None
        out["sarvam_ms"] = []
    if lang == "hi":
        okw = [r for r in rows if r["path"] in wl and wl[r["path"]]["hypotheses"]]
        out["whisper_large_n"] = len(okw)
        if okw:
            W, C = zip(*(_units(r["reference"], lang) for r in okw))
            hy = [[h[0] for h in wl[r["path"]]["hypotheses"]] for r in okw]
            out["whisper_large_wer"] = corpus([wer(r["reference"], h[0], lang) for r, h in zip(okw, hy)], W)
            out["whisper_large_cer"] = corpus([cer(r["reference"], h[0], lang) for r, h in zip(okw, hy)], C)
            out["whisper_large_oracle_wer"] = corpus([oracle(h, r["reference"], "wer", lang) for r, h in zip(okw, hy)], W)
            out["whisper_large_oracle_cer"] = corpus([oracle(h, r["reference"], "cer", lang) for r, h in zip(okw, hy)], C)
            out["whisper_large_ms_p50"] = float(np.percentile([wl[r["path"]]["ms"] for r in okw], 50))
    return out


def _pctl(ms: list[float]) -> dict:
    return {"n": len(ms), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))} if ms else {}


def sarvam_latency(rows: list[dict]) -> dict:
    d: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        d[r["lang"]] += r.get("sarvam_ms", [])
    return {lg: _pctl(v) for lg, v in d.items() if v}


def real_rows(sar: dict, wl: dict) -> list[dict]:
    """Per lang x condition baseline rows for the user's real clips (eval/manifest.csv)."""
    mp = baselines.SETS["real"]["manifest"]
    if not mp.exists():
        return []
    man = [r for r in baselines.load_manifest(mp) if (ROOT / r["path"]).exists()]
    g: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in man:
        g[(r["lang"], r["condition"])].append(r)
    order = ("normal", "whisper", "slurred")
    conds = sorted({c for _, c in g}, key=lambda c: (order.index(c) if c in order else 9, c))
    return [{"lang": lg, "condition": c, "n": len(g[(lg, c)]), **baseline_fields(g[(lg, c)], sar, wl)}
            for lg in BASE_LANGS for c in conds if g.get((lg, c))]


# ------------------------------------------------------------------ markdown


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def sarvam_cell(r: dict) -> str:
    s = f"{pct(r.get('sarvam_wer'))} / {pct(r.get('sarvam_cer'))}"
    return s + (f" ({r['sarvam_failed']} failed)" if r.get("sarvam_failed") else "")


def whisper_cell(r: dict) -> str:
    if r["lang"] != "hi":
        return "-"
    if r.get("whisper_large_wer") is None:
        return "pending"
    return f"{pct(r['whisper_large_wer'])} / {pct(r['whisper_large_cer'])}"


def headline_table(rows: list[dict], corrected: bool = True) -> list[str]:
    """Rows = condition. WER / CER pairs in %. `rows` already filtered to one language."""
    hi = rows[0]["lang"] == "hi"
    ours = rows[0].get("model_ids")
    head = ["| condition | N | ours top-1 (WER / CER) | ours oracle-of-5 (WER / CER) | ours + LLM-corrected (WER / CER) |"
            + (" Whisper large-v3 top-1 (WER / CER) |" if hi else "") + " Sarvam saaras:v4 top-1 (WER / CER) |",
            "|---|---:|---:|---:|---:|" + ("---:|" if hi else "") + "---:|"]
    out = list(head)
    for r in rows:
        out.append(f"| {r['condition']} | {r['n']} | {pct(r['top1_wer'])} / {pct(r['top1_cer'])} | "
                   f"{pct(r['oracle_wer'])} / {pct(r['oracle_cer'])} | "
                   f"{pct(r['corrected_wer']) if r['corrected_wer'] is not None else 'pending'} / "
                   f"{pct(r['corrected_cer']) if r['corrected_cer'] is not None else 'pending'} | "
                   + (f"{whisper_cell(r)} | " if hi else "") + f"{sarvam_cell(r)} |")
    return out


def real_table(rows: list[dict], lang: str) -> list[str]:
    hi = lang == "hi"
    out = ["| condition | N | ours (IndicWhisper / turbo) top-1, oracle, corrected | "
           + ("Whisper large-v3 top-1 (WER / CER) | " if hi else "") + "Sarvam saaras:v4 top-1 (WER / CER) |",
           "|---|---:|---|" + ("---:|" if hi else "") + "---:|"]
    for r in rows:
        if r["lang"] != lang:
            continue
        out.append(f"| {r['condition']} | {r['n']} | pending (n-best cache for real clips not built) | "
                   + (f"{whisper_cell(r)} | " if hi else "") + f"{sarvam_cell(r)} |")
    return out
