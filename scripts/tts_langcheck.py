"""Language-ID post-check for synthetic speech (shared by the TTS generation scripts).

  samples    scan data/tts_samples/<voice>_<lang>_<id>.wav (+ ta_<id>.wav, flagged only), regenerate failures
             with XTTS (new seed per attempt, temperature 0.5 for hi on attempts 2-3), max 3 attempts
  synthetic  scan data/synthetic/clean/{en,hi,ta}; --fix regenerates failing hi/ta clips via the IndicF5 path
             (ankahi.tts.speak, consent-checked); still-failing clips get lang_ok=no in
             data/synthetic/manifest.csv (column added; yes/no)

Results: logs/tts_langcheck.json.  Run: py -3.11 -m uv run python scripts/tts_langcheck.py samples|synthetic [--fix]
Never uses the user's voice (public voices only).
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ankahi.tts import langcheck  # noqa: E402

LOG = ROOT / "logs" / "tts_langcheck.json"
SAMPLES = ROOT / "data" / "tts_samples"
SYN = ROOT / "data" / "synthetic"


def _log(key: str, value) -> None:
    d = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    d[key] = value
    d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def _scan(paths: list[Path], expected) -> list[dict]:
    rows = []
    for p in paths:
        y, sr = sf.read(str(p), dtype="float32")
        lang, probs = langcheck.detect_language(y, sr)
        exp = expected(p)
        rows.append({"file": str(p.relative_to(ROOT)), "expected": exp, "detected": lang,
                     "p_expected": round(probs.get(exp, 0.0) + (probs.get("ur", 0.0) if exp == "hi" else 0.0), 3),
                     "ok": langcheck._canon(lang) == langcheck._canon(exp)})
    return rows


def _sample_lang(p: Path) -> str:
    parts = p.stem.split("_")
    return parts[-2] if len(parts) >= 3 else parts[0]


def run_samples() -> None:
    from ankahi import consent, tts

    paths = sorted(SAMPLES.glob("*.wav"))
    before = _scan(paths, _sample_lang)
    bad = [r for r in before if not r["ok"]]
    print(f"samples before: {len(bad)}/{len(before)} flagged", [(Path(r['file']).name, r["detected"]) for r in bad], flush=True)
    prompts = {(r["lang"], r["id"]): r["text"] for r in csv.DictReader((ROOT / "eval" / "prompts.csv").open(encoding="utf-8"))}
    fixed, still = [], []
    for r in bad:
        p = ROOT / r["file"]
        m = re.match(r"^(?P<voice>[a-z]+_[a-z]+)_(?P<lang>en|hi)_(?P<id>\d+)$", p.stem)
        vids = consent.voices_of(f"public_{m['voice']}") if m else []
        if not vids:
            still.append({**r, "note": "not regenerated (no registered XTTS voice for this name)"})
            continue
        ok = False
        for attempt in range(1, 4):
            temp = 0.5 if (m["lang"] == "hi" and attempt >= 2) else 0.7
            res = tts.speak(prompts[(m["lang"], m["id"])], m["lang"], vids[0], seed=int(m["id"]) + 1000 * attempt, temperature=temp)
            y, sr = tts.decode_wav(res)
            lang, _ = langcheck.detect_language(y, sr)
            if langcheck.check(y, sr, m["lang"]):
                p.write_bytes(base64.b64decode(res.wav_b64))  # keeps the SYNTHETIC INFO tags
                fixed.append({**r, "attempt": attempt, "temperature": temp, "detected_now": lang})
                ok = True
                break
        if not ok:
            still.append({**r, "note": "still wrong after 3 attempts (file kept, flagged)"})
    after = _scan(paths, _sample_lang)
    out = {"scanned": len(before), "flagged_before": len(bad), "fixed": len(fixed), "still_failing": len(still),
           "flagged_after": sum(not r["ok"] for r in after), "before": before, "fixed_clips": fixed,
           "still_failing_clips": still, "after": after, "model": langcheck.MODEL_ID,
           "candidates": list(langcheck.CANDIDATES), "equivalence": "hi~ur"}
    _log("tts_samples", out)
    print(json.dumps({k: out[k] for k in ("scanned", "flagged_before", "fixed", "still_failing", "flagged_after")}))


def run_synthetic(fix: bool) -> None:
    paths = sorted(p for lg in ("en", "hi", "ta") for p in (SYN / "clean" / lg).glob("*.wav"))
    t0 = time.time()
    before = _scan(paths, lambda p: p.parent.name)
    bad = [r for r in before if not r["ok"]]
    per = {lg: {"n": sum(r["expected"] == lg for r in before), "flagged": sum(r["expected"] == lg for r in bad)}
           for lg in ("en", "hi", "ta")}
    print(f"synthetic scan {time.time()-t0:.0f}s: {len(bad)}/{len(before)} flagged {per}", flush=True)
    _log("synthetic_scan", {"per_lang": per, "flagged": bad, "model": langcheck.MODEL_ID})
    fixed, still = [], list(bad)
    if fix and bad:
        fixed, still = _fix_synthetic(bad)
    _mark_manifest({Path(r["file"]).stem for r in still})
    _log("synthetic", {"scanned": len(before), "per_lang": per, "flagged": len(bad), "fixed": len(fixed),
                       "still_failing": len(still), "fix_attempted": fix, "still_failing_clips": still})
    print(json.dumps({"scanned": len(before), "flagged": len(bad), "fixed": len(fixed), "still_failing": len(still)}))


def _fix_synthetic(bad: list[dict]):
    import librosa

    from synth_common import SR, load_sentences
    from synth_tts_parler import check_clip, trim

    from ankahi.tts import decode_wav, speak

    fixed, still, regs, sents = [], [], {}, {}
    for r in bad:
        lg = r["expected"]
        if lg == "en":
            still.append(r)  # English is Parler (needs its own model); only flagged here
            continue
        regs.setdefault(lg, json.loads((SYN / "voices_public" / f"registry_{lg}.json").read_text(encoding="utf-8")))
        sents.setdefault(lg, {s["id"]: s for s in load_sentences(lg)})
        p = ROOT / r["file"]
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        v, s = regs[lg][int(re.search(r"-(\d\d)-", meta["voice"]).group(1))], sents[lg][p.stem]
        ok = False
        for attempt in range(1, 4):
            res = speak(s["text"], lg, v["voice_id"], seed=attempt)
            y, sr = decode_wav(res)
            if not langcheck.check(y, sr, lg):
                continue
            y = trim(librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR))
            if check_clip(y, s["n_words"]):
                continue
            pk = float(np.max(np.abs(y)))
            if pk > 0.891:
                y = y * (0.891 / pk)
            sf.write(p, y, SR, subtype="PCM_16")
            meta.update(duration_s=round(len(y) / SR, 3), lang_regenerated=True, lang_attempt=attempt)
            p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            fixed.append(r)
            ok = True
            break
        if not ok:
            still.append(r)
    return fixed, still


def _mark_manifest(bad_ids: set[str]) -> None:
    mp = SYN / "manifest.csv"
    rows = list(csv.DictReader(mp.open(encoding="utf-8", newline="")))
    cols = list(rows[0].keys())
    if "lang_ok" not in cols:
        cols.append("lang_ok")
    for r in rows:
        r["lang_ok"] = "no" if r["sentence_id"] in bad_ids else "yes"
    with mp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["samples", "synthetic"])
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    run_samples() if a.mode == "samples" else run_synthetic(a.fix)
