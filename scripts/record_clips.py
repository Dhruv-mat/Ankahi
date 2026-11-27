"""Record the M1 evaluation clips from eval/prompts.csv.

Shows each prompt, records from the default (close-talk) mic at 16 kHz mono,
saves data/clips/<lang>_<condition>_<id>.wav and rewrites eval/manifest.csv.
Clips are SIMULATED impaired speech; the manifest says so.

    uv run python scripts/record_clips.py --langs en,hi,ta --conditions whisper,slurred
    uv run python scripts/record_clips.py --list-devices
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "eval" / "prompts.csv"
MANIFEST = ROOT / "eval" / "manifest.csv"
CLIPS = ROOT / "data" / "clips"
VOCAB = ROOT / "data" / "user_vocab.json"  # personal, gitignored
SR = 16000

INSTRUCTIONS = {
    "normal": "Speak normally (baseline).",
    "whisper": "WHISPER with no voice, like after throat surgery.",
    "slurred": "Speak SLOWLY with a slack jaw and lazy tongue, blurring consonants (simulated dysarthria).",
}


def load_vocab() -> dict:
    if VOCAB.exists():
        return json.loads(VOCAB.read_text(encoding="utf-8"))
    print("Personal vocabulary (used in prompts 11-12 and later by the correction LLM).")
    vocab = {}
    for lang in ("en", "hi", "ta"):
        vocab[lang] = {
            "PERSON": input(f"  [{lang}] a family member's name, as you'd write it in {lang} script: ").strip(),
            "MEDICINE": input(f"  [{lang}] a medicine name, in {lang} script: ").strip(),
        }
    VOCAB.parent.mkdir(parents=True, exist_ok=True)
    VOCAB.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab


def record() -> np.ndarray:
    input("    [Enter] to START")
    chunks = []
    stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=lambda d, *_: chunks.append(d.copy()))
    with stream:
        input("    recording... [Enter] to STOP")
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype=np.float32)


def read_manifest() -> dict:
    if not MANIFEST.exists():
        return {}
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        return {row["path"]: row for row in csv.DictReader(f)}


def write_manifest(rows: dict) -> None:
    fields = ["path", "lang", "speaker", "condition", "simulated", "reference"]
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,hi,ta")
    ap.add_argument("--conditions", default="whisper,slurred")
    ap.add_argument("--speaker", default="dhruv")
    ap.add_argument("--redo", action="store_true", help="re-record clips that already exist")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    langs, conds = args.langs.split(","), args.conditions.split(",")
    vocab = load_vocab()
    with PROMPTS.open(encoding="utf-8", newline="") as f:
        prompts = [p for p in csv.DictReader(f) if p["lang"] in langs]

    CLIPS.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    print(f"Mic: {sd.query_devices(kind='input')['name']}. Keep it at the same distance every time.\n")

    for cond in conds:
        print(f"=== Condition: {cond}. {INSTRUCTIONS[cond]} ===")
        for p in prompts:
            text = p["text"].format(**vocab[p["lang"]])
            rel = f"data/clips/{p['lang']}_{cond}_{p['id']}.wav"
            if (ROOT / rel).exists() and not args.redo:
                continue
            while True:
                print(f"\n[{p['lang']} {cond} {p['id']}]  {text}")
                audio = record()
                peak = float(np.abs(audio).max()) if audio.size else 0.0
                print(f"    {len(audio) / SR:.1f}s, peak {peak:.2f}" + ("  (very quiet)" if peak < 0.02 else ""))
                if len(audio) / SR > 30:
                    print("    over 30 s; the n-best path needs clips of 30 s or less. Re-recording.")
                    continue
                answer = input("    keep? [Enter]=yes, r=redo, q=quit: ").strip().lower()
                if answer == "r":
                    continue
                if answer == "q":
                    sys.exit("Stopped; earlier clips are saved.")
                break
            sf.write(ROOT / rel, audio, SR, subtype="PCM_16")
            manifest[rel] = {"path": rel, "lang": p["lang"], "speaker": args.speaker, "condition": cond,
                             "simulated": "yes", "reference": text}
            write_manifest(manifest)
    print(f"\nDone. {len(manifest)} clips in {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped; recorded clips are saved.")
