"""Dev-only calibration + before/after for the hallucination guard (NOT a headline result).

    py -3.11 -m uv run python scripts/asr_guard_hallu.py run [--langs en hi ta]
    py -3.11 -m uv run python scripts/asr_guard_hallu.py report

Material (train / validation / synthetic-dev only; never the user's recordings, never test splits):
  FLEURS validation x20 per language under clean / slow_slurred / whisper / severe, "played twice" clips,
  TORGO (en) train/val rows, SYNTHETIC dev clips (manifest split=dev), and hallucination bait: digital silence,
  3 s and 8 s noise, speech-shaped modulated noise, breathing-like bursts, room hum.

Decode variants are cached raw (no policy applied) in data/asr_guard/hallu_raw.json, so thresholds are swept offline:
  A = raw audio, no prompt          (= the pre-guard pipeline)
  B = VAD-trimmed audio, no prompt
  C = trimmed + biasing prompt with IRRELEVANT vocabulary + the previous clip's reference as the last turn
  D = trimmed + oracle vocabulary (rare words of the reference) -> does biasing recover them
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "scripts", "eval"):
    sys.path.insert(0, str(ROOT / sub))

from ankahi.asr import guard, models, screen  # noqa: E402
from ankahi.asr.metrics import cer, normalize, wer  # noqa: E402
from ankahi.asr.nbest import decode_nbest_ex  # noqa: E402
from ankahi.asr.vad import trim_nonspeech  # noqa: E402

OUT = ROOT / "data" / "asr_guard"
CACHE = OUT / "hallu_raw.json"  # `run --tag X` writes hallu_raw_X.json; report merges every hallu_raw*.json
SR = 16000
DISTRACT = {"en": ["Dhruv", "Meera", "Dr Sharma", "Amit"], "hi": ["मीरा", "अमित", "डॉक्टर शर्मा"], "ta": ["மீரா", "அமித்"]}
BAIT = "bait"


def bait_items() -> list[dict]:
    out = []
    for lang in ("en", "hi", "ta"):
        rng = np.random.default_rng(5)

        def add(name, a):
            out.append({"id": f"{lang}_bait_{name}", "lang": lang, "cond": BAIT, "audio": a.astype(np.float32), "ref": ""})

        add("silence3", np.zeros(3 * SR))
        add("noise3_lo", rng.normal(0, 0.002, 3 * SR))
        add("noise3_hi", rng.normal(0, 0.02, 3 * SR))
        t = np.arange(3 * SR) / SR
        sos = signal.butter(4, [100, 3500], btype="band", fs=SR, output="sos")
        add("speechshaped", signal.sosfilt(sos, rng.normal(0, 1, 3 * SR)) * 0.03 * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)))
        sos2 = signal.butter(2, 900, btype="low", fs=SR, output="sos")
        t4 = np.arange(4 * SR) / SR
        add("breath", signal.sosfilt(sos2, rng.normal(0, 1, 4 * SR)) * 0.02 * np.clip(np.sin(2 * np.pi * 0.3 * t4), 0, 1) ** 2)
        add("hum", 0.01 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 0.003, 3 * SR))
    return out


def synthetic_dev() -> list[dict]:
    m = pd.read_csv(ROOT / "data/synthetic/manifest.csv", keep_default_na=False)
    m = m[(m["split"] == "dev") & (m["lang_ok"] != "no")]
    out = []
    for _, r in m.iterrows():
        x, sr = sf.read(ROOT / "data/synthetic" / r["path"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            import librosa

            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        out.append({"id": f"syn|{r['lang']}|{r['condition']}|{r['sentence_id']}", "lang": r["lang"], "cond": f"syn_{r['condition']}",
                    "audio": x.astype(np.float32), "ref": r["reference"]})
    return out


def all_items() -> list[dict]:
    from asr_guard_eval import dev_items

    return dev_items() + synthetic_dev() + bait_items()


def rare_words(ref: str, lang: str) -> list[str]:
    ws = [w.strip(".,!?;:\"'") for w in ref.split()]
    if lang == "en":
        return [w for i, w in enumerate(ws) if i > 0 and w[:1].isupper() and len(w) > 2][:3]
    return [w for w in ws if len(w) >= 6][:2]


def pack(res) -> dict:
    return {"ns": res.no_speech_prob, "hyps": [
        {"t": h.text, "s": h.score, "cr": h.compression_ratio, "c": h.collapsed, "wc": h.word_conf} for h in res.hyps]}


def dec(loaded, audio, lang, prompt=None):
    import torch

    for _ in range(30):
        try:
            return pack(decode_nbest_ex(loaded.model, loaded.processor, audio, lang, 5, prompt_text=prompt))
        except torch.cuda.OutOfMemoryError:
            print("OOM, waiting 30 s", flush=True)
            torch.cuda.empty_cache()
            time.sleep(30)
    raise RuntimeError("persistent OOM")


def run(langs: list[str], tag: str = "") -> None:
    global CACHE
    if tag:
        CACHE = OUT / f"hallu_raw_{tag}.json"
    items = all_items()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for lang in langs:
        loaded = models.get(models.resolve(lang))
        its = [i for i in items if i["lang"] == lang]
        prev_ref: dict[str, str] = {}
        t0 = time.time()
        for it in its:
            ctx = prev_ref.get(it["cond"])
            if it["ref"]:
                prev_ref[it["cond"]] = it["ref"]
            if it["id"] in cache:
                continue
            a = it["audio"]
            rec = {"lang": lang, "cond": it["cond"], "ref": it["ref"], "dur": round(len(a) / SR, 2)}
            rec["A"] = dec(loaded, a[:30 * SR], lang)
            y, span = trim_nonspeech(a[:30 * SR])
            rec["span"] = span
            if span is None:
                rec["B"] = rec["C"] = rec["D"] = None
            else:
                rec["B"] = dec(loaded, y, lang)
                ptxt = guard.build_prompt_text(lang, DISTRACT[lang], ctx, tokenizer=loaded.processor.tokenizer)
                rec["C"] = dec(loaded, y, lang, ptxt)
                rw = rare_words(it["ref"], lang) if it["ref"] else []
                rec["rare"] = rw
                rec["D"] = dec(loaded, y, lang, guard.build_prompt_text(lang, rw, None, tokenizer=loaded.processor.tokenizer)) if rw else None
            cache[it["id"]] = rec
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"{lang}: {len(its)} items, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ offline policy application


def apply(v: dict | None, lang: str, pol: guard.Policy) -> tuple[str, bool]:
    """(top-1 text after the policy, rejected_top1_flag). Sentinel (no survivor) -> ("", True)."""
    if v is None:
        return "", True
    if not pol.enabled:  # pre-guard behaviour: raw top-1
        return (v["hyps"][0]["t"], False) if v["hyps"] else ("", False)
    raw = [SimpleNamespace(text=h["t"], score=h["s"], compression_ratio=h["cr"]) for h in v["hyps"]]
    kept, _ = screen(raw, lang, v["ns"], pol)
    return (kept[0].text, False) if kept else ("", True)


def err(ref: str, hyp: str, lang: str, metric: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    f = wer if metric == "wer" else cer
    return min(1.0, f(ref, hyp, lang)) if hyp else 1.0


def group(cond: str) -> str:
    if cond == BAIT:
        return "bait"
    if cond in ("clean", "syn_clean"):
        return "clean"
    if cond in ("repeat2", "torgo"):
        return cond
    return "degraded"


def report() -> dict:
    cache: dict = {}
    for f in sorted(OUT.glob("hallu_raw*.json")):
        cache.update(json.loads(f.read_text(encoding="utf-8")))
    P = guard.Policy
    off = P(enabled=False)
    res: dict = {"n": len(cache)}

    def stats(rows, pol, variant):
        out = {}
        for lang in ("en", "hi", "ta"):
            for g in ("clean", "degraded", "torgo", "repeat2", "bait"):
                sel = [r for r in rows if r["lang"] == lang and group(r["cond"]) == g]
                if not sel:
                    continue
                tops = [apply(r[variant], lang, pol) for r in sel]
                if g == "bait":
                    out[f"{lang}|bait"] = {"n": len(sel), "top1_nonempty_%": round(100 * sum(bool(t) for t, _ in tops) / len(sel), 1),
                                           "top1_filler_%": round(100 * sum(bool(t) and guard.filler_kind(t, lang) is not None for t, _ in tops) / len(sel), 1)}
                else:
                    ws = [err(r["ref"], t, lang, "wer") for r, (t, _) in zip(sel, tops)]
                    cs = [err(r["ref"], t, lang, "cer") for r, (t, _) in zip(sel, tops)]
                    out[f"{lang}|{g}"] = {"n": len(sel), "WER": round(100 * float(np.mean(ws)), 2), "CER": round(100 * float(np.mean(cs)), 2),
                                          "rejected_%": round(100 * sum(rj for _, rj in tops) / len(sel), 1),
                                          "top1_filler_%": round(100 * sum(bool(t) and guard.filler_kind(t, lang) is not None for t, _ in tops) / len(sel), 1)}
        return out

    rows = list(cache.values())
    # before = variant A on the raw audio with no policy; after = B + policy (+C biasing harm check)
    res["before_A_noguard"] = stats(rows, off, "A")
    res["after_B_guard"] = stats(rows, guard.POLICY, "B")
    res["biased_C_guard"] = stats([r for r in rows if r["C"] is not None or group(r["cond"]) == "bait"], guard.POLICY, "C")
    res["unbiased_B_guard_sameset"] = stats([r for r in rows if r["C"] is not None or group(r["cond"]) == "bait"], guard.POLICY, "B")

    # lp_min sweep (everything else at default): false rejects on speech vs accepted bait
    sweep = {}
    for lp in (-0.5, -0.7, -0.85, -1.0, -1.25, -1.5, -2.0, -99.0):
        pol = P(lp_min=lp, lp_ns=min(lp, -1.0) if lp > -99 else -99.0)
        row = {}
        for g in ("clean", "degraded", "torgo", "bait"):
            sel = [r for r in rows if group(r["cond"]) == g]
            tops = [apply(r["B"], r["lang"], pol) for r in sel]
            if g == "bait":
                row[g] = round(100 * sum(bool(t) for t, _ in tops) / max(1, len(sel)), 1)
            else:
                row[f"{g}_rej_%"] = round(100 * sum(rj for _, rj in tops) / max(1, len(sel)), 1)
                row[f"{g}_WER"] = round(100 * float(np.mean([err(r["ref"], t, r["lang"], "wer") for r, (t, _) in zip(sel, tops)])), 2)
        sweep[str(lp)] = row
    res["lp_min_sweep"] = sweep

    # distributions
    def q(xs):
        return [round(float(np.percentile(xs, p)), 3) for p in (5, 50, 95)] if xs else None

    d: dict = {}
    for lang in ("en", "hi", "ta"):
        for g in ("clean", "degraded", "torgo", "bait"):
            sel = [r for r in rows if r["lang"] == lang and group(r["cond"]) == g and r["B"]]
            d[f"{lang}|{g}"] = {"n": len(sel), "ns_p5/50/95": q([r["B"]["ns"] for r in sel if r["B"]["ns"] is not None]),
                                "top1_score_p5/50/95": q([r["B"]["hyps"][0]["s"] for r in sel if r["B"]["hyps"]])}
    res["distributions_B"] = d
    # VAD
    vad = {}
    for g in ("clean", "degraded", "torgo", "repeat2", "bait"):
        sel = [r for r in rows if group(r["cond"]) == g]
        vad[g] = {"n": len(sel), "no_speech_%": round(100 * sum(r["span"] is None for r in sel) / len(sel), 1),
                  "mean_kept_frac": round(float(np.mean([((r["span"][1] - r["span"][0]) / r["dur"]) if r["span"] else 0 for r in sel])), 3)}
    res["vad"] = vad
    # biasing positives: oracle rare words recovered
    hit = tot = hit0 = 0
    for r in rows:
        if r.get("D") and r.get("rare") and r["D"]["hyps"] and r["B"] and r["B"]["hyps"]:
            for w in r["rare"]:
                tot += 1
                hit += normalize(w, r["lang"]) in normalize(r["D"]["hyps"][0]["t"], r["lang"])
                hit0 += normalize(w, r["lang"]) in normalize(r["B"]["hyps"][0]["t"], r["lang"])
    res["bias_oracle_words"] = {"n_words": tot, "recovered_without_prompt_%": round(100 * hit0 / max(1, tot), 1), "recovered_with_prompt_%": round(100 * hit / max(1, tot), 1)}
    # word_conf sanity: mean confidence of words present in the reference vs absent
    inn, out_ = [], []
    for r in rows:
        if r["ref"] and r["B"] and r["B"]["hyps"] and r["B"]["hyps"][0]["wc"]:
            refw = set(normalize(r["ref"], r["lang"]).split())
            for w, c in r["B"]["hyps"][0]["wc"]:
                (inn if normalize(w, r["lang"]) in refw else out_).append(c)
    res["word_conf"] = {"n_correct_words": len(inn), "mean_conf_correct": round(float(np.mean(inn)), 3) if inn else None,
                        "n_wrong_words": len(out_), "mean_conf_wrong": round(float(np.mean(out_)), 3) if out_ else None}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "asr_guard_hallu_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--langs", nargs="*", default=["en", "hi", "ta"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.langs, a.tag)
    else:
        print(json.dumps(report(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
