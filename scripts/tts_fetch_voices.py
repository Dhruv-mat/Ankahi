"""Fetch two PUBLIC, permissively licensed test voices (NOT the user's voice) for M3.

en: LJSpeech 1.1 (Keith Ito, public domain), via the parquet mirror MikhailT/lj-speech.
hi: Google FLEURS hi_in (CC-BY-4.0), via the dataset-viewer parquet branch of google/fleurs.

Both are streamed (only the first parquet row groups are read). Output:
  data/public_voices/{en_ljspeech,hi_fleurs}.wav  (16 kHz mono, 10-15 s)
  data/public_voices/{...}.json                   (attribution, ids, transcript)
Then creates consent records (speaker_is_user=False, purpose "test voice, public licence").

Run: py -3.11 -m uv run python scripts/tts_fetch_voices.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi import config  # noqa: E402

OUT = config.DATA / "public_voices"
SR = 16000
TARGET_S = (10.0, 15.0)


def _decode(audio) -> tuple[np.ndarray, int]:
    if isinstance(audio, dict) and audio.get("bytes"):
        y, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    elif isinstance(audio, dict) and "array" in audio:
        y, sr = np.asarray(audio["array"], dtype=np.float32), audio["sampling_rate"]
    else:  # datasets >= 4 AudioDecoder
        s = audio.get_all_samples()
        y, sr = s.data.numpy().mean(axis=0).astype(np.float32), s.sample_rate
    if y.ndim > 1:
        y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y, SR


def _stream(repo: str, data_files: str):
    from datasets import Audio, load_dataset

    ds = load_dataset("parquet", data_files=data_files, split="train", streaming=True)
    return ds.cast_column("audio", Audio(decode=False))


def fetch_ljspeech() -> dict:
    """Concatenate consecutive LJSpeech utterances (one speaker) to 10-15 s."""
    ds = _stream("MikhailT/lj-speech", "hf://datasets/MikhailT/lj-speech/data/full-00000-of-00008-0cc4e31b6b21f574.parquet")
    parts, ids, texts, total = [], [], [], 0.0
    gap = np.zeros(int(0.25 * SR), dtype=np.float32)
    for row in ds:
        y, _ = _decode(row["audio"])
        if total + len(y) / SR > TARGET_S[1]:
            continue
        parts += [y, gap]
        ids.append(row["audio"].get("path") or row.get("file"))
        texts.append(row.get("normalized_text") or row.get("spoken_text"))
        total += len(y) / SR + 0.25
        if total >= TARGET_S[0]:
            break
    wav = np.concatenate(parts[:-1])
    path = OUT / "en_ljspeech.wav"
    sf.write(path, wav, SR, subtype="PCM_16")
    meta = {
        "lang": "en", "file": path.name, "duration_s": round(len(wav) / SR, 2),
        "source": "LJSpeech-1.1 (Keith Ito, 2017), https://keithito.com/LJ-Speech-Dataset/",
        "mirror": "https://huggingface.co/datasets/MikhailT/lj-speech",
        "licence": "Public domain (LJSpeech); mirror card tags CC-BY-4.0",
        "speaker": "LJSpeech single female reader (LibriVox volunteer, public domain recordings)",
        "utterance_ids": ids, "ref_text": " ".join(texts),
    }
    return meta


def fetch_fleurs() -> dict:
    """Pick one female hi_in FLEURS utterance of 10-15 s (same-gender impostor for LJSpeech)."""
    ds = _stream("google/fleurs", "hf://datasets/google/fleurs@refs%2Fconvert%2Fparquet/hi_in/test/0000.parquet")
    for row in ds:
        if row.get("gender") not in (1, "female", "FEMALE"):
            continue
        y, _ = _decode(row["audio"])
        y, _ = librosa.effects.trim(y, top_db=35)
        if TARGET_S[0] <= len(y) / SR <= TARGET_S[1]:
            break
    else:
        raise RuntimeError("no suitable FLEURS clip found")
    path = OUT / "hi_fleurs.wav"
    sf.write(path, y, SR, subtype="PCM_16")
    src_name = row["audio"].get("path") if isinstance(row["audio"], dict) else None
    return {
        "lang": "hi", "file": path.name, "duration_s": round(len(y) / SR, 2),
        "source": "Google FLEURS (Conneau et al., 2022), https://huggingface.co/datasets/google/fleurs",
        "licence": "CC-BY-4.0",
        "config_split": "hi_in/test", "fleurs_sentence_id": row.get("id"),
        "fleurs_audio_file": src_name or row.get("path"), "gender": "female",
        "ref_text": row.get("raw_transcription") or row.get("transcription"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from ankahi.consent import grant

    metas = [fetch_ljspeech(), fetch_fleurs()]
    for m in metas:
        stem = Path(m["file"]).stem
        (OUT / f"{stem}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        grant(
            user_id=f"public_{stem}",
            voice_owner_name=m["speaker"] if "speaker" in m else f"FLEURS hi_in speaker ({m['fleurs_audio_file']})",
            speaker_is_user=False,
            purpose="test voice, public licence",
            consent_given_by="voice_owner",
            relationship="public dataset speaker (CC-BY / public-domain licence)",
        )
        print(json.dumps(m))


if __name__ == "__main__":
    main()
