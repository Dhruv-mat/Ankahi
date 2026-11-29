"""FALLBACK only: fetch PUBLIC FLEURS reference voices for the SYNTHETIC dataset (never the user's voice).

Used when Indic Parler-TTS is unavailable: Tamil and Hindi are then rendered with IndicF5 cloning public
Google FLEURS (CC-BY-4.0) speakers.  Candidates come from the TRAIN split of {lang}_in; FLEURS has no
speaker ids, so distinct voices are selected by ECAPA similarity (pairwise cosine < --max-sim),
alternating gender.  Each voice gets a ConsentRecord (speaker_is_user=False, purpose
"synthetic dataset, public CC-BY licence") and is registered through ankahi.tts.register_voice.

Output (gitignored): data/synthetic/voices_public/{lang}_NN.{wav,json} and registry_{lang}.json
(voice_id, user_id, FLEURS ids for attribution).

Run (main venv): py -3.11 -m uv run python scripts/synth_fetch_fleurs_voices.py --lang ta --n 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.tts_fetch_voices import SR, _decode, _stream  # noqa: E402
from synth_common import SYN  # noqa: E402

OUT = SYN / "voices_public"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ta", choices=["ta", "hi"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-sim", type=float, default=0.55)
    ap.add_argument("--scan", type=int, default=400)
    args = ap.parse_args()
    from ankahi.consent import grant
    from ankahi.tts import register_voice
    from ankahi.tts.similarity import similarity

    OUT.mkdir(parents=True, exist_ok=True)
    pq = f"hf://datasets/google/fleurs@refs%2Fconvert%2Fparquet/{args.lang}_in/train/0000.parquet"
    ds = _stream("google/fleurs", pq)
    chosen: list[dict] = []
    want_gender = ["female", "male"]
    for k, row in enumerate(ds):
        if len(chosen) >= args.n or k >= args.scan:
            break
        g = "female" if row.get("gender") in (1, "FEMALE", "female") else "male"
        if g != want_gender[len(chosen) % 2] and sum(c["gender"] == g for c in chosen) >= (args.n + 1) // 2:
            continue
        y, _ = _decode(row["audio"])
        y, _ = librosa.effects.trim(y, top_db=35)
        dur = len(y) / SR
        if not (6.5 <= dur <= 12.0):
            continue
        idx = len(chosen)
        p = OUT / f"{args.lang}_{idx:02d}.wav"
        sf.write(p, y, SR, subtype="PCM_16")
        if any(similarity(p, OUT / c["file"]) >= args.max_sim for c in chosen):
            p.unlink()
            continue
        text = (row.get("raw_transcription") or row.get("transcription")).strip()
        chosen.append({
            "lang": args.lang, "file": p.name, "duration_s": round(dur, 2), "gender": g,
            "source": "Google FLEURS (Conneau et al., 2022), https://huggingface.co/datasets/google/fleurs",
            "licence": "CC-BY-4.0 (attribute: Google FLEURS)", "config_split": f"{args.lang}_in/train",
            "fleurs_sentence_id": row.get("id"), "fleurs_audio_file": row["audio"].get("path") or row.get("path"),
            "ref_text": text,
        })
        print("picked", p.name, g, round(dur, 1), row.get("id"), flush=True)
    if len(chosen) < args.n:
        raise RuntimeError(f"only found {len(chosen)} distinct voices")

    reg = []
    for i, c in enumerate(chosen):
        uid = f"synth_{args.lang}_fleurs_{i:02d}"
        rec = grant(user_id=uid, voice_owner_name=f"FLEURS {args.lang}_in speaker ({c['fleurs_audio_file']})",
                    speaker_is_user=False, purpose="synthetic dataset, public CC-BY licence",
                    consent_given_by="voice_owner", relationship="public dataset speaker (CC-BY / public-domain licence)")
        # hi is opted in to IndicF5 per voice (default hi -> XTTS, CPML non-commercial); ta is IndicF5 anyway
        vid = register_voice(uid, OUT / c["file"], c["ref_text"], rec, for_langs=(args.lang,), engine="indicf5")
        c.update(user_id=uid, voice_id=vid)
        (OUT / c["file"]).with_suffix(".json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
        reg.append(c)
    (OUT / f"registry_{args.lang}.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"registered {len(reg)} voices for {args.lang}")


if __name__ == "__main__":
    main()
