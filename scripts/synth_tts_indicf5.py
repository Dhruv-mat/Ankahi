"""FALLBACK renderer for the SYNTHETIC dataset: Tamil with IndicF5 cloning PUBLIC FLEURS voices.

SYNTHETIC DATA (see data/synthetic/README.md).  Used because the Indic Parler-TTS gate was not open.
Goes through Ankahi's normal consent path: each public FLEURS speaker has a ConsentRecord
(speaker_is_user=False, purpose "synthetic dataset, public CC-BY licence") and every clip is produced
by ankahi.tts.speak(), which re-checks consent per call.  Never the user's voice.

Prereq: scripts/synth_fetch_fleurs_voices.py --lang ta  (writes data/synthetic/voices_public/registry_ta.json)
Run (main venv): py -3.11 -m uv run python scripts/synth_tts_indicf5.py --langs ta [--limit N]
Same output layout and checks as synth_tts_parler.py; resumable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from synth_common import SR, SYN, clean_path, load_sentences  # noqa: E402
from synth_tts_parler import check_clip, trim  # noqa: E402

from ankahi.tts import langcheck  # noqa: E402

ENGINE_MODEL = "ai4bharat/IndicF5 (voice cloning of public CC-BY FLEURS speakers)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=["ta"])
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from ankahi.tts import decode_wav, speak

    fail_log = SYN / "clean_failures.jsonl"
    for lang in args.langs:
        reg = json.loads((SYN / "voices_public" / f"registry_{lang}.json").read_text(encoding="utf-8"))
        rows = load_sentences(lang)
        if args.limit:
            rows = rows[: args.limit]
        t0 = time.time()
        done = 0
        for i, r in enumerate(rows):
            if clean_path(lang, r["id"]).exists():
                continue
            v = reg[i % len(reg)]
            label = f"FLEURS-{lang}-{i % len(reg):02d}-{v['gender']}"
            ok = False
            for attempt in range(args.attempts):
                try:
                    res = speak(r["text"], lang, v["voice_id"])
                    assert res.synthetic is True
                    y, sr = decode_wav(res)
                    if not langcheck.check(y, sr, lang):  # wrong language spoken -> retry like any failed check
                        raise ValueError('wrong_language')
                    y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
                    y = trim(y)
                    why = check_clip(y, r["n_words"])
                except Exception as e:  # noqa: BLE001
                    why = [f"error:{type(e).__name__}:{str(e)[:120]}"]
                    y = np.zeros(0, dtype=np.float32)
                if not why:
                    peak = float(np.max(np.abs(y)))
                    if peak > 0.891:
                        y = y * (0.891 / peak)
                    p = clean_path(lang, r["id"])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(p, y, SR, subtype="PCM_16")
                    p.with_suffix(".json").write_text(json.dumps({
                        "voice": label, "description": f"IndicF5 clone of FLEURS {v['config_split']} id {v['fleurs_sentence_id']} "
                                                       f"({v['fleurs_audio_file']}), {v['gender']}",
                        "model": ENGINE_MODEL, "seed": None, "attempt": attempt + 1,
                        "duration_s": round(len(y) / SR, 3), "synthetic": True}, ensure_ascii=False), encoding="utf-8")
                    ok = True
                    break
            if not ok:
                with open(fail_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": r["id"], "lang": lang, "voice": label, "reasons": why}, ensure_ascii=False) + "\n")
            done += 1
            if done % 25 == 0:
                print(f"[{lang}] {i+1}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
        print(f"[{lang}] finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
