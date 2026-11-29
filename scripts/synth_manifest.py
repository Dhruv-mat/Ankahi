"""Build data/synthetic/manifest.csv and data/synthetic/README.md for the SYNTHETIC dataset.

Run (main venv): py -3.11 -m uv run python scripts/synth_manifest.py
Columns: path, lang, sentence_id, category, voice, condition, severity, params (json),
reference, duration_s, synthetic, split.  `path` is relative to data/synthetic/.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_common import (  # noqa: E402
    CONDITIONS, LANGS, SEVERITIES, SYN, assign_splits, clean_path, cond_path, load_all_sentences,
)

COLS = ["path", "lang", "sentence_id", "category", "voice", "condition", "severity", "params",
        "reference", "duration_s", "synthetic", "split"]


def build() -> list[dict]:
    sents = load_all_sentences()
    splits = assign_splits(sents)
    rows = []
    for lang in LANGS:
        for r in sents[lang]:
            cp = clean_path(lang, r["id"])
            if not cp.exists():
                continue
            meta = json.loads(cp.with_suffix(".json").read_text(encoding="utf-8"))
            base = dict(lang=lang, sentence_id=r["id"], category=r["category"], voice=meta["voice"],
                        reference=r["text"], synthetic="yes", split=splits[r["id"]])
            rows.append({**base, "path": cp.relative_to(SYN).as_posix(), "condition": "clean",
                         "severity": "none", "duration_s": round(sf.info(cp).duration, 3),
                         "params": json.dumps({"tts_model": meta["model"], "description": meta["description"],
                                               "seed": meta["seed"]}, ensure_ascii=False)})
            for cond in CONDITIONS:
                p = cond_path(cond, lang, r["id"])
                side = p.with_suffix(".json")
                if not (p.exists() and side.exists()):
                    continue
                sd = json.loads(side.read_text(encoding="utf-8"))
                rows.append({**base, "path": p.relative_to(SYN).as_posix(), "condition": cond,
                             "severity": sd["severity"], "duration_s": round(sf.info(p).duration, 3),
                             "params": json.dumps(sd["params"], ensure_ascii=False)})
    return rows


def readme(rows: list[dict]) -> str:
    cnt = Counter((r["lang"], r["condition"], r["severity"]) for r in rows)
    spl = Counter((r["lang"], r["split"]) for r in rows if r["condition"] == "clean")
    voices = {lg: sorted({r["voice"] for r in rows if r["lang"] == lg}) for lg in LANGS}
    t = ["# data/synthetic: SYNTHETIC damaged-speech dataset", "",
         "**SYNTHETIC: every clip here is machine-generated speech with simulated damage. "
         "Never use it for headline metrics.** Manifest column `synthetic=yes` on every row.", "",
         "## What it is",
         "Written Hindi / English / Tamil sentences (healthcare-access domain, written for Ankahi, "
         "`sentences/`) rendered once each as clean speech by a TTS engine (see Sources), then "
         "degraded by signal processing into three conditions: `whisper` (LPC resynthesis with white-noise "
         "excitation), `slurred` (time-stretch, formant/consonant smearing, low-pass, quieter) and `noisy` "
         "(real DEMAND ward/cafeteria/office noise at 0-20 dB SNR plus occasional monitor beeps). "
         "Each degraded clip has a severity (mild/moderate/severe, equal thirds per language and condition) "
         "with randomised parameters stored in `params`. Method details: header of `scripts/synth_degrade.py`.", "",
         "## Sources and licences",
         "- **TTS (as actually used):** English = `parler-tts/parler-tts-mini-v1` (Apache-2.0, ungated; named speakers "
         "Jon, Lea, Gary, Jenna, Mike, Laura). Tamil = AI4Bharat IndicF5 (MIT) cloning public Google FLEURS ta_in TRAIN "
         "speakers (CC-BY-4.0, https://huggingface.co/datasets/google/fleurs; ids in the table below), each with a consent "
         "record (speaker_is_user=False, purpose 'synthetic dataset, public CC-BY licence'), synthesised through ankahi.tts.speak. "
         "Hindi = AI4Bharat IndicF5 (MIT) cloning public Google FLEURS hi_in TRAIN speakers (CC-BY-4.0; ids below), same consent "
         "path as Tamil: each voice was registered with engine='indicf5' (a per-voice opt-in; default hi in ankahi.tts stays XTTS v2, "
         "CPML non-commercial, which was NOT used). Indic Parler-TTS (planned for Hindi) is gated and was not accessible to the token's account. "
         "No Sarvam / Bulbul output is used anywhere (Sarvam ToS 10.5(a) forbids ML training/testing use).",
         "- **Noise: DEMAND** (Diverse Environments Multichannel Acoustic Noise Database), Thiemann, Ito & Vincent, 2013, "
         "Zenodo doi:10.5281/zenodo.1227121, https://zenodo.org/records/1227121. Zenodo lists the licence as CC BY 4.0 while "
         "the record description says CC BY-SA 3.0; both are recorded here and the noise is attributed. "
         "Used: OHALLWAY, PCAFETER, OOFFICE, OMEETING (16 kHz). The noise files are not redistributed in the repo (data/ is gitignored); "
         "mixtures contain modified DEMAND material.",
         "- **Sentences:** written for Ankahi (no external corpus).", "",
         "## Layout",
         "`sentences/` text, `clean/{lang}/` TTS output (+ .json metadata), `{whisper,slurred,noisy}/{lang}/` degraded clips "
         "(+ .json params), `noise/` DEMAND zips and extracted channels, `manifest.csv`. All audio 16 kHz mono PCM_16. "
         "Splits: 80/10/10 train/dev/test per sentence (all variants of a sentence share a split), stratified by language and category, "
         "fixed seed. DEMAND files are split in time (train 0-70%, dev 70-85%, test 85-100%) so noise windows do not leak across splits.", "",
         "## Voices (as used)"]
    for lg in LANGS:
        t.append(f"- {lg}: {', '.join(voices[lg]) or 'none yet'}")
    for code, name in (("hi", "Hindi"), ("ta", "Tamil")):
        reg = SYN / "voices_public" / f"registry_{code}.json"
        if reg.exists():
            t += ["", f"## {name} reference voices (public FLEURS {code}_in train clips, CC-BY-4.0, attribution: Google FLEURS, Conneau et al. 2022)",
                  "", "| label | gender | FLEURS sentence id | FLEURS audio file |", "|---|---|---|---|"]
            for i, v in enumerate(json.loads(reg.read_text(encoding="utf-8"))):
                t.append(f"| FLEURS-{code}-{i:02d}-{v['gender']} | {v['gender']} | {v['fleurs_sentence_id']} | {v['fleurs_audio_file']} |")
    t += ["", "## Counts (clips)", "", "| lang | condition | mild | moderate | severe | none |", "|---|---|---|---|---|---|"]
    for lg in LANGS:
        for c in ("clean",) + CONDITIONS:
            t.append(f"| {lg} | {c} | " + " | ".join(str(cnt[(lg, c, s)]) for s in SEVERITIES + ("none",)) + " |")
    t += ["", "Sentences per split (clean clips): " + ", ".join(f"{lg}/{s}={spl[(lg, s)]}" for lg in LANGS
                                                              for s in ("train", "dev", "test")), ""]
    return "\n".join(t)


def main() -> None:
    rows = build()
    with open(SYN / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (SYN / "README.md").write_text(readme(rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {SYN/'manifest.csv'}")


if __name__ == "__main__":
    main()
