"""Fetch PUBLIC Tamil test voices (Google FLEURS ta_in, CC-BY-4.0). NOT the user's voice.

Picks, from the ta_in test split (streamed; only the first parquet shard is read):
  ta_fleurs_ref.wav   female, 8-14 s   -> reference for IndicF5 (with its exact transcript)
  ta_fleurs_imp_f.wav female, 6-14 s   -> same-gender impostor (a different recording; FLEURS has no speaker ids,
                                          so ECAPA real-vs-real similarity is recorded in the json to show it is a different voice)
  ta_fleurs_imp_m.wav male,   6-14 s   -> cross-gender impostor
Output in data/public_voices/ (gitignored): 16 kHz mono wav + json with attribution, sentence id, audio file, transcript.
Creates consent records public_ta_fleurs_ref (speaker_is_user=False, purpose "test voice, public licence").

Run: py -3.11 -m uv run python scripts/tts_fetch_ta_voices.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi import config  # noqa: E402
from scripts.tts_fetch_voices import SR, _decode, _stream  # noqa: E402

OUT = config.DATA / "public_voices"
PARQUET = "hf://datasets/google/fleurs@refs%2Fconvert%2Fparquet/ta_in/test/0000.parquet"
FEMALE, MALE = (1, "female", "FEMALE"), (0, "male", "MALE")
WANT = {  # name -> (genders, min_s, max_s)
    "ta_fleurs_ref": (FEMALE, 8.0, 14.0),
    "ta_fleurs_imp_f": (FEMALE, 6.0, 14.0),
    "ta_fleurs_imp_m": (MALE, 6.0, 14.0),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = _stream("google/fleurs", PARQUET)
    got: dict[str, dict] = {}
    seen_files = set()
    for row in ds:
        if len(got) == len(WANT):
            break
        name = next((n for n in WANT if n not in got and row.get("gender") in WANT[n][0]), None)
        if name is None:
            continue
        y, _ = _decode(row["audio"])
        y, _ = librosa.effects.trim(y, top_db=35)
        dur = len(y) / SR
        _, lo, hi = WANT[name]
        if not (lo <= dur <= hi):
            continue
        fname = row["audio"].get("path") or row.get("path")
        if fname in seen_files:
            continue
        seen_files.add(fname)
        sf.write(OUT / f"{name}.wav", y, SR, subtype="PCM_16")
        got[name] = {
            "lang": "ta", "file": f"{name}.wav", "duration_s": round(dur, 2),
            "source": "Google FLEURS (Conneau et al., 2022), https://huggingface.co/datasets/google/fleurs",
            "licence": "CC-BY-4.0 (attribute: Google FLEURS)",
            "config_split": "ta_in/test", "fleurs_sentence_id": row.get("id"), "fleurs_audio_file": fname,
            "gender": "female" if row.get("gender") in FEMALE else "male",
            "ref_text": (row.get("raw_transcription") or row.get("transcription")).strip(),
        }
    missing = set(WANT) - set(got)
    if missing:
        raise RuntimeError(f"no suitable FLEURS clip for {missing}")

    from ankahi.consent import grant
    from ankahi.tts.similarity import similarity

    for name, m in got.items():
        m["ecapa_vs_ref"] = round(similarity(OUT / "ta_fleurs_ref.wav", OUT / m["file"]), 3)
        (OUT / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: m[k] for k in ("file", "duration_s", "fleurs_sentence_id", "fleurs_audio_file", "gender", "ecapa_vs_ref")}))
    grant(
        user_id="public_ta_fleurs_ref",
        voice_owner_name=f"FLEURS ta_in speaker ({got['ta_fleurs_ref']['fleurs_audio_file']})",
        speaker_is_user=False,
        purpose="test voice, public licence",
        consent_given_by="voice_owner",
        relationship="public dataset speaker (CC-BY / public-domain licence)",
    )


if __name__ == "__main__":
    main()
