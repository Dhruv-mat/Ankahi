"""Vaani (ARTPARK-IISc/Vaani-transcription-part, Hindi) stage-1 data prep.

    # download selected Hindi shards (needs HF_TOKEN with the dataset's access accepted)
    py -3.11 -m uv run python scripts/asr_vaani_prep.py download --train-shards 0 60 120 170 --val-shards 0
    # clean transcripts, pick ~4.5 h train + ~25 min speaker-disjoint dev, write wavs + manifest
    py -3.11 -m uv run python scripts/asr_vaani_prep.py build --train-hours 4.5 --dev-minutes 25

Output (gitignored): data/vaani/wav/<split>/*.wav (16 kHz mono int16) and
data/vaani/manifest.csv with columns
    path, split, duration_s, transcript (cleaned, ready for training), transcript_raw,
    speaker, gender, state, district.
The Hugging Face rows carry no speaker column, but the original file name does
(IISc_VaaniProject_<S|M|K>_<State>_<District>_<speaker token>_<image>_...wav); we parse it. The dev
set is made speaker-disjoint from train by construction (train speakers are removed from
dev candidates). See docs/research/vaani.md for the cleaning rules.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = "ARTPARK-IISc/Vaani-transcription-part"
RAW = ROOT / "data" / "vaani" / "raw"
OUT = ROOT / "data" / "vaani"
N_TRAIN_SHARDS, N_VAL_SHARDS = 177, 52

MIN_S, MAX_S = 1.0, 25.0
MIN_CPS, MAX_CPS = 2.5, 25.0  # normalised characters per second sanity band
MAX_UTT_PER_SPK_TRAIN, MAX_UTT_PER_SPK_DEV = 40, 6

_GLOSS = re.compile(r"\{[^{}]*\}")  # {english gloss} after a Devanagari transliteration
_TAG = re.compile(r"</?[A-Za-z_ ]+>")  # <noise> ... </noise>, <pause>, <horn>; inner text is kept
_EVENT = re.compile(r"\[[^\[\]]*\]")  # [breathing], [lip_smack], [laugh] ...
_DROP_EVENT = re.compile(r"\[\s*unintelligible\s*\]|<\s*unintelligible\s*>", re.I)
_LATIN = re.compile(r"[A-Za-z]")
_DIGIT = re.compile(r"[0-9]")


def clean_transcript(raw: str) -> str | None:
    """Vaani transcript -> plain Devanagari text in ankahi.asr.metrics.normalize('hi') form.

    Returns None when the utterance should be dropped: it contains [unintelligible] (the
    transcript is known to be incomplete), a truncation marker '--', leftover Latin letters
    or digits after cleaning, or fewer than 2 words.
    """
    from ankahi.asr.metrics import normalize

    t = unicodedata.normalize("NFC", raw or "")
    if _DROP_EVENT.search(t) or "--" in t:
        return None
    t = _GLOSS.sub(" ", t)
    t = _TAG.sub(" ", t)
    t = _EVENT.sub(" ", t)
    t = normalize(t, "hi")
    if _LATIN.search(t) or _DIGIT.search(t) or len(t.split()) < 2:
        return None
    return t


def speaker_of(path: str) -> str:
    parts = Path(path).name.split("_")
    # State and district never contain '_' in the file names, so token 5 is always the
    # speaker/session token (numeric id in the Goa/Maharashtra/... files, "<Name><digits>" or a
    # device id elsewhere). It is the best available proxy for speaker identity.
    return parts[5] if len(parts) > 5 else "unk"


def shard_name(split: str, i: int) -> str:
    n = N_TRAIN_SHARDS if split == "train" else N_VAL_SHARDS
    return f"audio/Hindi/{split}-{i:05d}-of-{n:05d}.parquet"


def download(a) -> None:
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download

    load_dotenv(ROOT / ".env")
    tok = os.getenv("HF_TOKEN")
    for split, ids in (("train", a.train_shards), ("validation", a.val_shards)):
        for i in ids:
            p = hf_hub_download(REPO, shard_name(split, i), repo_type="dataset", token=tok, local_dir=RAW)
            print(p, f"{Path(p).stat().st_size / 2**20:.0f} MB", flush=True)


def _rows(split: str):
    import pyarrow.parquet as pq

    files = sorted((RAW / "audio" / "Hindi").glob(f"{split}-*.parquet"))
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            df = pf.read_row_group(g, columns=["audio", "gender", "state", "district", "transcript"]).to_pandas()
            for r in df.itertuples(index=False):
                yield r


def _candidates(split: str):
    import soundfile as sf

    out, drop = [], {"unclean": 0, "duration": 0, "cps": 0}
    for r in _rows(split):
        c = clean_transcript(r.transcript)
        if c is None:
            drop["unclean"] += 1
            continue
        info = sf.info(io.BytesIO(r.audio["bytes"]))
        dur = info.frames / info.samplerate
        if not (MIN_S <= dur <= MAX_S) or info.samplerate != 16000:
            drop["duration"] += 1
            continue
        if not (MIN_CPS <= len(c.replace(" ", "")) / dur <= MAX_CPS):
            drop["cps"] += 1
            continue
        out.append((r, c, dur))
    return out, drop


def build(a) -> None:
    import numpy as np
    import pandas as pd
    import soundfile as sf

    rng = np.random.default_rng(a.seed)
    rows, stats = [], {}
    sel_spk: set[str] = set()
    for split, budget_s, cap, tag in (("train", a.train_hours * 3600, MAX_UTT_PER_SPK_TRAIN, "train"),
                                      ("validation", a.dev_minutes * 60, MAX_UTT_PER_SPK_DEV, "dev")):
        cands, drop = _candidates(split)
        order = rng.permutation(len(cands))
        per, tot, picked = {}, 0.0, []
        for i in order:
            r, c, dur = cands[i]
            spk = speaker_of(r.audio["path"])
            if tag == "dev" and spk in sel_spk:  # keep dev speaker-disjoint from train
                continue
            if per.get(spk, 0) >= cap:
                continue
            if tot >= budget_s:
                break
            per[spk] = per.get(spk, 0) + 1
            tot += dur
            picked.append((r, c, dur, spk))
        if tag == "train":
            # speakers of ALL train candidates are excluded from dev, not only the picked ones
            sel_spk = {speaker_of(r.audio["path"]) for r, _, _ in cands}
        d = OUT / "wav" / tag
        d.mkdir(parents=True, exist_ok=True)
        for r, c, dur, spk in picked:
            name = Path(r.audio["path"]).name
            wav, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            p = d / name
            sf.write(p, wav, 16000, subtype="PCM_16")
            rows.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"), "split": tag, "duration_s": round(dur, 3),
                "transcript": c, "transcript_raw": r.transcript, "speaker": spk, "gender": r.gender,
                "state": r.state, "district": r.district,
            })
        stats[tag] = {"candidates": len(cands), "dropped": drop, "selected": len(picked), "hours": round(tot / 3600, 2),
                      "speakers": len({x[3] for x in picked})}
        print(tag, stats[tag], flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "manifest.csv", index=False, encoding="utf-8")
    tr, dv = m[m.split == "train"], m[m.split == "dev"]
    assert not (set(tr.speaker) & set(dv.speaker)), "dev/train speaker overlap"
    print("manifest", len(m), "train speakers", tr.speaker.nunique(), "dev speakers", dv.speaker.nunique(),
          "train states", tr.state.value_counts().to_dict(), "dev states", dv.state.value_counts().to_dict())


# --- XL build: more shards, code-mixed first, dev frozen to the original VAANI_HI dev ---------------
_GLOSS_LATIN = re.compile(r"\{[^{}]*[A-Za-z][^{}]*\}")
# Common English loanwords as written in Devanagari (used only when the transcript has no {gloss}).
LOANWORDS = set("""स्कूल फोन मोबाइल टीवी टेलीविजन कंप्यूटर लैपटॉप ट्रेन टैक्सी ऑटो कार बाइक स्कूटर साइकिल स्टेशन
टिकट बैंक एटीएम कार्ड डॉक्टर हॉस्पिटल नर्स मेडिकल फोटो कैमरा वीडियो फेसबुक व्हाट्सएप यूट्यूब इंटरनेट नेट
सेल्फी लाइट लैंप बल्ब फैन कूलर एसी फ्रिज गैस सिलेंडर पेन पेंसिल बुक कॉपी टीचर क्लास कॉलेज यूनिवर्सिटी
एग्जाम रिजल्ट मार्केट शॉप होटल रेस्टोरेंट पार्टी बर्थडे केक गिफ्ट चॉकलेट बिस्किट आइसक्रीम पिज्जा
बर्गर टाइम मिनट सैलरी जॉब ऑफिस कंपनी फैक्ट्री इंजीनियर पुलिस रोड ट्रैफिक सिग्नल पार्क गार्डन ग्राउंड क्रिकेट
मैच टीम प्लेयर गेम टेंट लाइटिंग डेकोरेशन फंक्शन प्रोग्राम ओके थैंक्यू सॉरी प्लीज हेलो बाय""".split())


def codemix_flag(raw: str, cleaned: str) -> tuple[bool, str]:
    """True if the utterance is code-mixed. Reason: 'gloss' ({english word} after a Devanagari
    transliteration, the annotators' own marker) or 'loanword' (Devanagari English-loanword list)."""
    if _GLOSS_LATIN.search(raw or ""):
        return True, "gloss"
    if any(w in LOANWORDS for w in cleaned.split()):
        return True, "loanword"
    return False, ""


def _meta_candidates(split: str, dev_spk: set[str]):
    """Like _candidates but keeps only (file, row_group, row) pointers, not audio bytes (20 shards ~ 10 GB)."""
    import pyarrow.parquet as pq
    import soundfile as sf

    out, drop = [], {"unclean": 0, "duration": 0, "cps": 0, "dev_speaker": 0}
    for f in sorted((RAW / "audio" / "Hindi").glob(f"{split}-*.parquet")):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            df = pf.read_row_group(g, columns=["audio", "gender", "state", "district", "transcript"]).to_pandas()
            for i, r in enumerate(df.itertuples(index=False)):
                c = clean_transcript(r.transcript)
                if c is None:
                    drop["unclean"] += 1
                    continue
                spk = speaker_of(r.audio["path"])
                if spk in dev_spk:
                    drop["dev_speaker"] += 1
                    continue
                info = sf.info(io.BytesIO(r.audio["bytes"]))
                dur = info.frames / info.samplerate
                if not (MIN_S <= dur <= MAX_S) or info.samplerate != 16000:
                    drop["duration"] += 1
                    continue
                if not (MIN_CPS <= len(c.replace(" ", "")) / dur <= MAX_CPS):
                    drop["cps"] += 1
                    continue
                cm, why = codemix_flag(r.transcript, c)
                out.append({"file": str(f), "g": g, "i": i, "c": c, "dur": dur, "spk": spk, "cm": cm, "why": why,
                            "raw": r.transcript, "gender": r.gender, "state": r.state, "district": r.district,
                            "name": Path(r.audio["path"]).name})
    return out, drop


def build_xl(a) -> None:
    """Train: all downloaded train shards, <=cap utts/speaker, code-mixed utterances taken first up to
    --cm-share of the hour budget, then the rest (random). Dev: the 208 speaker-disjoint clips of the
    original manifest.csv copied unchanged (same text cleaning), so VAANI_HI / VAANI_HI_XL dev numbers
    are comparable; train speakers that also appear in dev are excluded."""
    import collections

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import soundfile as sf

    old = pd.read_csv(OUT / "manifest.csv", encoding="utf-8")
    dev = old[old.split == "dev"].copy()
    dev_spk = set(dev.speaker)
    rng = np.random.default_rng(a.seed)
    cands, drop = _meta_candidates("train", dev_spk)
    n_cm = sum(c["cm"] for c in cands)
    print("candidates", len(cands), "code-mixed", n_cm, f"({n_cm / len(cands):.1%})", "dropped", drop, flush=True)
    budget = a.train_hours * 3600
    per, tot, picked = collections.Counter(), 0.0, []
    order = rng.permutation(len(cands))
    for pool_cm, limit in ((True, budget * a.cm_share), (False, budget)):
        for k in order:
            c = cands[k]
            if c["cm"] != pool_cm or c.get("taken"):
                continue
            if tot >= limit or per[c["spk"]] >= a.cap_per_speaker:
                continue
            c["taken"] = True
            per[c["spk"]] += 1
            tot += c["dur"]
            picked.append(c)
    d = OUT / "wav" / "train_xl"
    d.mkdir(parents=True, exist_ok=True)
    groups = collections.defaultdict(list)
    for c in picked:
        groups[(c["file"], c["g"])].append(c)
    rows = []
    for (f, g), items in groups.items():
        df = pq.ParquetFile(f).read_row_group(g, columns=["audio"]).to_pandas()
        for c in items:
            wav, _ = sf.read(io.BytesIO(df.audio.iloc[c["i"]]["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            p = d / c["name"]
            sf.write(p, wav, 16000, subtype="PCM_16")
            rows.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "split": "train", "duration_s": round(c["dur"], 3),
                         "transcript": c["c"], "transcript_raw": c["raw"], "speaker": c["spk"], "gender": c["gender"],
                         "state": c["state"], "district": c["district"], "codemix": c["cm"], "codemix_why": c["why"]})
    flags = [codemix_flag(r, t) for r, t in zip(dev.transcript_raw, dev.transcript)]
    dev["codemix"], dev["codemix_why"] = [f[0] for f in flags], [f[1] for f in flags]
    m = pd.concat([pd.DataFrame(rows), dev], ignore_index=True)
    m.to_csv(OUT / "manifest_xl.csv", index=False, encoding="utf-8")
    tr = m[m.split == "train"]
    assert not (set(tr.speaker) & dev_spk), "dev/train speaker overlap"
    st = {"train_utts": len(tr), "train_hours": round(tr.duration_s.sum() / 3600, 2),
          "codemix_hours": round(tr[tr.codemix].duration_s.sum() / 3600, 2),
          "codemix_utt_share": round(float(tr.codemix.mean()), 3), "codemix_why": tr.codemix_why.value_counts().to_dict(),
          "speakers": int(tr.speaker.nunique()), "states": tr.state.value_counts().to_dict(),
          "dev_utts": int((m.split == "dev").sum()), "dev_codemix_share": round(float(dev.codemix.mean()), 3),
          "candidates": len(cands), "candidate_codemix_share": round(n_cm / len(cands), 3), "dropped": drop}
    print(st, flush=True)
    (OUT / "manifest_xl_stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--train-shards", type=int, nargs="*", default=[0, 60, 120, 170])
    d.add_argument("--val-shards", type=int, nargs="*", default=[0])
    b = sub.add_parser("build")
    b.add_argument("--train-hours", type=float, default=4.5)
    b.add_argument("--dev-minutes", type=float, default=25)
    b.add_argument("--seed", type=int, default=1234)
    x = sub.add_parser("build-xl")
    x.add_argument("--train-hours", type=float, default=18.0)
    x.add_argument("--cm-share", type=float, default=0.5, help="max share of the hour budget filled with code-mixed utts first")
    x.add_argument("--cap-per-speaker", type=int, default=40)
    x.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    {"download": download, "build": build, "build-xl": build_xl}[a.cmd](a)


if __name__ == "__main__":
    main()
