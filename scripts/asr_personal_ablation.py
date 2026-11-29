"""Held-out ablation of the personal LoRA adapters (guarded production decoder, n-best 5).

    PYTHONIOENCODING=utf-8 py -3.11 -m uv run python scripts/asr_personal_ablation.py

Primary: the user's held-out mumbled sentences (data/personal/lora_manifest.csv split=test; never trained on,
never used for early stopping or for choosing the live adapter). Rows per language:
  hi: base | VAANI_HI (Vaani only) | DHRUV_HI (personal only) | DHRUV_HI_VAANI (Vaani + personal)
  en: base | DHRUV_EN
Metrics (ankahi.asr.metrics.normalize, jiwer): corpus top-1 WER/CER and best-of-5 (oracle: per clip the hypothesis
with the fewest errors, chosen separately for WER and CER). Paired bootstrap (10000 resamples of clips, percentile 95 % CI)
of the corpus-metric difference to a reference row, plus per-clip better/worse/same counts on top-1 WER errors.
Secondary: the 60 older eval clips (eval/manifest.csv; normal / whisper / slurred; different conditions) top-1 only.
Adapters are applied regardless of their own use_adapter flag (ANKAHI_ASR_FORCE_ADAPTERS=1) so every row is scored.
No transcripts are written to the log, only error counts. Output: logs/personal_ablation.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from ankahi.asr import models, transcribe  # noqa: E402
from ankahi.asr.metrics import normalize  # noqa: E402

ROWS = {
    "hi": [("base", None), ("VAANI_HI", "VAANI_HI"), ("DHRUV_HI", "DHRUV_HI"), ("DHRUV_HI_VAANI", "DHRUV_HI_VAANI")],
    "en": [("base", None), ("DHRUV_EN", "DHRUV_EN")],
}
PAIRS = {
    "hi": [("VAANI_HI", "base"), ("DHRUV_HI", "base"), ("DHRUV_HI_VAANI", "base"), ("DHRUV_HI_VAANI", "VAANI_HI"), ("DHRUV_HI_VAANI", "DHRUV_HI")],
    "en": [("DHRUV_EN", "base")],
}
B = 10000
METRICS = ("wer", "cer", "wer_best5", "cer_best5")


def errs(ref: str, hyp: str, lang: str) -> tuple[int, int, int, int]:
    """(word errors, ref words, char errors, ref chars) after normalisation."""
    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not r:
        return (0, 0, 0, 0)
    nw, nc = len(r.split()), len(r)
    if not h:
        return (nw, nw, nc, nc)
    w, c = jiwer.process_words(r, h), jiwer.process_characters(r, h)
    return (w.substitutions + w.deletions + w.insertions, nw, c.substitutions + c.deletions + c.insertions, nc)


def decode_rows(lang: str, user: str | None, clips: list[tuple[np.ndarray, str]]) -> list[dict]:
    out = []
    for audio, ref in clips:
        res = transcribe(audio, lang, user_id=user, n_best=5)
        hyps = [h.text for h in res.hypotheses] or [""]
        e = [errs(ref, h, lang) for h in hyps]
        out.append({
            "top1": e[0],
            "best5_w": min(e, key=lambda x: x[0] / max(1, x[1]))[:2],
            "best5_c": min(e, key=lambda x: x[2] / max(1, x[3]))[2:],
            "n_hyps": len(res.hypotheses), "reliable": bool(res.reliable), "adapter_id": res.adapter_id,
        })
    return out


def arrays(rec: list[dict]):
    return (
        np.array([r["top1"] for r in rec], dtype=float),
        np.array([r["best5_w"] for r in rec], dtype=float),
        np.array([r["best5_c"] for r in rec], dtype=float),
    )


def corpus_idx(arr, idx) -> dict:
    t, bw, bc = (a[idx] for a in arr)
    return {
        "wer": t[:, 0].sum() / t[:, 1].sum(), "cer": t[:, 2].sum() / t[:, 3].sum(),
        "wer_best5": bw[:, 0].sum() / bw[:, 1].sum(), "cer_best5": bc[:, 0].sum() / bc[:, 1].sum(),
    }


def paired(a: list[dict], b: list[dict], seed: int = 0) -> dict:
    """Adapter a minus reference b (negative = a better); paired bootstrap over clips."""
    rng = np.random.default_rng(seed)
    n = len(a)
    aa, ab = arrays(a), arrays(b)
    allidx = np.arange(n)
    ca, cb = corpus_idx(aa, allidx), corpus_idx(ab, allidx)
    delta = {k: ca[k] - cb[k] for k in METRICS}
    ds = {k: [] for k in METRICS}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        x, y = corpus_idx(aa, idx), corpus_idx(ab, idx)
        for k in METRICS:
            ds[k].append(x[k] - y[k])
    ci = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in ds.items()}
    pa, pb = [x["top1"][0] for x in a], [x["top1"][0] for x in b]
    better, worse = sum(x < y for x, y in zip(pa, pb)), sum(x > y for x, y in zip(pa, pb))
    return {
        "delta": {k: round(float(v), 4) for k, v in delta.items()}, "ci95": ci,
        "wer_ci_excludes_zero": not (ci["wer"][0] <= 0 <= ci["wer"][1]),
        "clips_better_worse_same": [better, worse, n - better - worse], "n": n,
    }


def summarize(recs: dict, pairs) -> dict:
    out: dict = {"rows": {}, "paired_vs": {}}
    for k, rec in recs.items():
        c = corpus_idx(arrays(rec), np.arange(len(rec)))
        out["rows"][k] = {m: round(float(v), 4) for m, v in c.items()}
        out["rows"][k]["n_clips"] = len(rec)
        out["rows"][k]["n_unreliable_or_empty"] = sum((not r["reliable"]) or r["n_hyps"] == 0 for r in rec)
        out["rows"][k]["adapter_ids_seen"] = sorted({str(r["adapter_id"]) for r in rec})
    for a, b in pairs:
        if a in recs and b in recs:
            out["paired_vs"][f"{a} - {b}"] = paired(recs[a], recs[b])
    return out


def main() -> None:
    t0 = time.time()
    man = pd.read_csv(ROOT / "data" / "personal" / "lora_manifest.csv", keep_default_na=False)
    result: dict = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decoder": "ankahi.asr.transcribe (guarded: VAD trim, hallucination rules), n_best=5",
        "bootstrap": {"resamples": B, "ci": "percentile 95%, paired over clips; delta = row minus reference row (negative = better)"},
        "primary": {}, "secondary": {},
    }
    old = pd.read_csv(ROOT / "eval" / "manifest.csv", keep_default_na=False)
    old = old[old["lang"].isin(["hi", "en"])]
    for lang in ("hi", "en"):
        test = man[(man["lang"] == lang) & (man["split"] == "test")]
        clips = [(sf.read(ROOT / w, dtype="float32")[0], r) for w, r in zip(test["wav"], test["reference"])]
        mins = sum(len(a) for a, _ in clips) / 16000 / 60
        o = old[old["lang"] == lang]
        oclips = [(sf.read(ROOT / p, dtype="float32")[0], r) for p, r in zip(o["path"], o["reference"])]
        dev = man[(man["lang"] == lang) & (man["split"] == "dev")]
        vclips = [(sf.read(ROOT / w, dtype="float32")[0], r) for w, r in zip(dev["wav"], dev["reference"])]
        prim, sec, val = {}, {}, {}
        for name, uid in ROWS[lang]:
            if uid and not (ROOT / "data" / "adapters" / uid / "adapter_config.json").exists():
                print("skip missing adapter", uid, flush=True)
                continue
            prim[name] = decode_rows(lang, uid, clips)
            sec[name] = decode_rows(lang, uid, oclips)
            val[name] = decode_rows(lang, uid, vclips)
            c = corpus_idx(arrays(prim[name]), np.arange(len(clips)))
            print(lang, name, {k: round(float(v), 3) for k, v in c.items()}, f"{time.time() - t0:.0f}s", flush=True)
        result["primary"][lang] = {"n_test_clips": len(clips), "test_minutes": round(mins, 2), **summarize(prim, PAIRS[lang])}
        result.setdefault("validation_carveout", {})[lang] = {
            "note": "validation carve-out (from TRAIN sentences; used for early stopping and for choosing the live adapter)",
            "n_clips": len(vclips), **summarize(val, [])}
        conds = o["condition"].tolist()
        result["secondary"][lang] = {"note": "older eval clips (eval/manifest.csv, speaker dhruv, different recording conditions; not the Personalise style)"}
        for cond in ("normal", "whisper", "slurred"):
            idx = [i for i, c in enumerate(conds) if c == cond]
            sub = {k: [v[i] for i in idx] for k, v in sec.items()}
            result["secondary"][lang][cond] = {"n_clips": len(idx), **summarize(sub, PAIRS[lang])}
    result["adapter_meta"] = {}
    keys = ("use_adapter", "base_val_wer", "lora_val_wer", "base_val_cer", "lora_val_cer", "n_val", "n_wer_eval", "n_train", "steps", "stop",
            "best_val_loss", "init_val_loss", "rank", "lr", "dropout", "encoder_layers", "peak_vram_gb", "wall_s")
    for n in ("VAANI_HI", "DHRUV_HI", "DHRUV_HI_VAANI", "DHRUV_EN"):
        p = ROOT / "data" / "adapters" / n / "meta.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            result["adapter_meta"][n] = {k: m.get(k) for k in keys}
    result["wall_s"] = round(time.time() - t0, 1)
    (ROOT / "logs" / "personal_ablation.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    models.unload()
    print("wrote logs/personal_ablation.json")


if __name__ == "__main__":
    main()
