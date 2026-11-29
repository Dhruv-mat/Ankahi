"""Recording mode endpoints (mounted on the token-protected router by main.py).

Browser uploads lossless 16-bit WAV at the mic's native rate; the server downmixes and resamples
(scipy resample_poly) and stores 16 kHz mono PCM_16 clips for the eval pipeline.

    data/clips/{lang}/{condition}/NNN.wav + references.txt   (+ eval/manifest.csv upsert)
    data/voice_ref/{lang}_{ts}.wav (16k), {lang}_{ts}_24k.wav, {lang}_{ts}.txt
    data/video/{lang}/{condition}/NNN.{webm|mp4} + NNN.wav + references.txt
    personalise / phrase-bank sessions: see record_sessions.py (included at the bottom of this file)
Every save is logged to logs/record.jsonl. Reference voices stay on this machine (data/ is gitignored).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
import threading
import time
from datetime import datetime
from math import gcd
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from ankahi import config

router = APIRouter(prefix="/record")

LANGS = ("hi", "en", "ta")
CONDITIONS = ("normal", "whisper", "slurred")
INSTRUCTIONS = {  # mirrors scripts/record_clips.py
    "normal": "Speak normally (baseline).",
    "whisper": "WHISPER with no voice, like after throat surgery.",
    "slurred": "Speak SLOWLY with a slack jaw and lazy tongue, blurring consonants (simulated dysarthria).",
}
MAX_TAKE_S = 10.0  # guided session: auto-stop is 8 s; hard server limit 10 s
VOICE_REF_S = (20.0, 75.0)
MAX_VIDEO_AUDIO_S = 120.0
MAX_AUDIO_BYTES = 60 * 1024 * 1024
MAX_VIDEO_BYTES = 150 * 1024 * 1024
SR = 16000

# Patchable in tests. ANKAHI_RECORD_ROOT redirects all writes (clips, video, voice refs,
# manifest, log) to another tree, e.g. for browser end-to-end tests that must not touch real data.
_root_override = os.getenv("ANKAHI_RECORD_ROOT")
ROOT: Path = Path(_root_override) if _root_override else config.ROOT
DATA: Path = ROOT / "data" if _root_override else config.DATA
PROMPTS_CSV: Path = config.ROOT / "eval" / "prompts.csv"
PARAGRAPHS_JSON: Path = config.ROOT / "eval" / "voice_paragraphs.json"
MANIFEST: Path = ROOT / "eval" / "manifest.csv"
LOG: Path = ROOT / "logs" / "record.jsonl"
PERSONAL_CSV: Path = config.ROOT / "eval" / "personal_sentences.csv"
PHRASE_CSV: Path = config.ROOT / "eval" / "phrase_bank.csv"
PERSONAL_MANIFEST: Path = ROOT / "eval" / "personal_manifest.csv"
PHRASE_MANIFEST: Path = ROOT / "eval" / "phrasebank_manifest.csv"
SPEAKER = "dhruv"
_lock = threading.Lock()


# ---------------------------------------------------------------- helpers


def _lang(v: str) -> str:
    if v not in LANGS:
        raise HTTPException(400, f"lang must be one of {LANGS}")
    return v


def _cond(v: str) -> str:
    if v not in CONDITIONS:
        raise HTTPException(400, f"condition must be one of {CONDITIONS}")
    return v


def _pid(v: str) -> str:
    v = (v or "").strip()
    if not v.isascii() or not v.isdigit() or not (1 <= int(v) <= 999):
        raise HTTPException(400, "prompt_id must be digits only (1-999)")
    return f"{int(v):03d}"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _log(kind: str, **fields) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "kind": kind, **fields}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _read_upload(f: UploadFile, limit: int, what: str) -> bytes:
    data = f.file.read(limit + 1)
    if not data:
        raise HTTPException(400, f"empty {what} upload")
    if len(data) > limit:
        raise HTTPException(413, f"{what} larger than {limit // (1024 * 1024)} MB")
    return data


def _resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32)
    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(y, sr_out // g, sr_in // g).astype(np.float32)


def _decode_native(data: bytes) -> tuple[np.ndarray, int]:
    """Bytes -> (mono float32, native sample rate). WAV/FLAC/OGG via soundfile, else ffmpeg."""
    import soundfile as sf

    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:  # noqa: BLE001
        from ankahi.api import audio

        try:
            y = audio.decode(data, sr=48000, max_seconds=None)
        except audio.AudioError as e:
            raise HTTPException(400, str(e)) from e
        sr = 48000
    if y.size == 0 or not np.isfinite(y).all():
        raise HTTPException(400, "audio is empty or contains NaN/inf")
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _stats(y: np.ndarray, sr_in: int, sr: int = SR) -> dict:
    def db(x: float) -> float:
        return round(20 * math.log10(max(x, 1e-6)), 1)

    peak = float(np.abs(y).max()) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
    return {
        "duration_s": round(y.size / sr, 2),
        "peak_dbfs": db(peak),
        "rms_dbfs": db(rms),
        "clipped_fraction": round(float(np.mean(np.abs(y) >= 0.999)) if y.size else 0.0, 6),
        "sample_rate_in": sr_in,
    }


def _write_wav(path: Path, y: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(y, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    os.replace(tmp, path)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _sync_references(folder: Path, key: str, reference: str) -> None:
    ref_file = folder / "references.txt"
    entries: dict[str, str] = {}
    if ref_file.exists():
        for line in ref_file.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("\t")
            if k:
                entries[k] = v
    entries[key] = " ".join(reference.split())
    _atomic_write(ref_file, "".join(f"{k}\t{entries[k]}\n" for k in sorted(entries)))


MANIFEST_FIELDS = ["path", "lang", "speaker", "condition", "simulated", "reference"]


def _upsert_csv(path: Path, fields: list[str], row: dict) -> None:
    rows: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = {r["path"]: r for r in csv.DictReader(f)}
    rows[row["path"]] = row
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for k in sorted(rows):
        w.writerow({f: rows[k].get(f, "") for f in fields})
    _atomic_write(path, buf.getvalue())


def _upsert_manifest(row: dict) -> None:
    _upsert_csv(MANIFEST, MANIFEST_FIELDS, row)


def _prompt_rows(lang: str) -> list[dict]:
    with PROMPTS_CSV.open(encoding="utf-8", newline="") as f:
        return [
            {"id": r["id"], "text": r["text"], "roman": r.get("roman") or r["text"], "meaning": r.get("meaning") or "",
             "in_session": (r.get("in_session") or "").strip().lower() == "yes"}
            for r in csv.DictReader(f) if r["lang"] == lang
        ]


def _prompt_text(lang: str, pid: str) -> str | None:
    for r in _prompt_rows(lang):
        if r["id"].isdigit() and int(r["id"]) == int(pid):
            return r["text"]
    return None


# ---------------------------------------------------------------- endpoints


@router.get("/prompts")
def prompts(lang: str = Query(...)):
    _lang(lang)
    return {"lang": lang, "prompts": _prompt_rows(lang), "instructions": INSTRUCTIONS}


SESSION_LANGS = ("hi", "en")


@router.get("/session")
def session():
    """Ordered plan for the guided session: hi 01..10 then en 01..10, each normal/whisper/slurred."""
    takes = []
    for lang in SESSION_LANGS:
        for r in _prompt_rows(lang):
            if not r["in_session"]:
                continue
            for cond in CONDITIONS:
                takes.append({"lang": lang, "condition": cond, "prompt_id": str(int(r["id"])), "text": r["text"],
                              "roman": r["roman"], "meaning": r["meaning"]})
    paras = json.loads(PARAGRAPHS_JSON.read_text(encoding="utf-8"))
    paragraphs = [{"lang": lang, **{k: paras[lang].get(k, "") for k in ("roman", "text", "meaning")}}
                  for lang in SESSION_LANGS if lang in paras]
    return {"takes": takes, "paragraphs": paragraphs}


@router.get("/status")
def status(lang: str = Query(...), condition: str = Query(...)):
    import soundfile as sf

    _lang(lang), _cond(condition)
    folder = DATA / "clips" / lang / condition
    saved = []
    if folder.exists():
        for p in sorted(folder.glob("[0-9][0-9][0-9].wav")):
            try:
                dur = round(sf.info(str(p)).duration, 2)
            except Exception:  # noqa: BLE001
                dur = None
            saved.append({"id": p.stem, "duration_s": dur})
    return {"lang": lang, "condition": condition, "saved": saved}


@router.post("/take")
def take(
    audio_file: UploadFile | None = File(None, alias="audio"),
    lang: str = Form(...),
    condition: str = Form(...),
    prompt_id: str = Form(""),
    reference: str = Form(""),
):
    """Video for a take (same NNN as the clip). The audio part is optional (a 16 kHz wav beside the video)."""
    _lang(lang), _cond(condition)
    pid = _pid(prompt_id)
    ref = reference.strip() or _prompt_text(lang, pid) or ""
    if not ref:
        raise HTTPException(400, "reference text is required")
    y, sr_in = _decode_native(_read_upload(audio_file, MAX_AUDIO_BYTES, "audio"))
    dur = y.size / sr_in
    if dur > MAX_TAKE_S:
        raise HTTPException(413, f"take is {dur:.1f} s; the limit is {MAX_TAKE_S:.0f} s (n-best path). Record it again, shorter.")
    y16 = _resample(y, sr_in, SR)
    out = DATA / "clips" / lang / condition / f"{pid}.wav"
    with _lock:
        _write_wav(out, y16, SR)
        _sync_references(out.parent, pid, ref)
        _upsert_manifest({
            "path": _rel(out), "lang": lang, "speaker": SPEAKER, "condition": condition,
            "simulated": "no" if condition == "normal" else "yes", "reference": ref,
        })
    res = {"path": _rel(out), **_stats(y16, sr_in)}
    _log("take", lang=lang, condition=condition, prompt_id=pid, **res)
    return res


@router.post("/voice_ref")
def voice_ref(
    audio_file: UploadFile = File(..., alias="audio"),
    lang: str = Form(...),
    transcript: str = Form(""),
    roman: str = Form(""),
):
    _lang(lang)
    y, sr_in = _decode_native(_read_upload(audio_file, MAX_AUDIO_BYTES, "audio"))
    dur = y.size / sr_in
    lo, hi = VOICE_REF_S
    if dur < lo or dur > hi:
        raise HTTPException(400, f"voice reference is {dur:.1f} s; it must be {lo:.0f}-{hi:.0f} s")
    y16, y24 = _resample(y, sr_in, SR), _resample(y, sr_in, 24000)
    stem = f"{lang}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder = DATA / "voice_ref"
    with _lock:
        _write_wav(folder / f"{stem}.wav", y16, SR)
        _write_wav(folder / f"{stem}_24k.wav", y24, 24000)
        _atomic_write(folder / f"{stem}.txt", transcript.strip() + "\n")
        if roman.strip():
            _atomic_write(folder / f"{stem}.roman.txt", roman.strip() + "\n")
    res = {"path": _rel(folder / f"{stem}.wav"), "path_24k": _rel(folder / f"{stem}_24k.wav"),
           "has_transcript": bool(transcript.strip()), **_stats(y16, sr_in)}
    _log("voice_ref", lang=lang, **res)
    return res


@router.post("/video")
def video(
    video_file: UploadFile = File(..., alias="video"),
    audio_file: UploadFile | None = File(None, alias="audio"),
    lang: str = Form(...),
    condition: str = Form(...),
    prompt_id: str = Form(""),
    reference: str = Form(""),
):
    """Video for a take (same NNN as the clip). The audio part is optional (a 16 kHz wav beside the video)."""
    _lang(lang), _cond(condition)
    pid = _pid(prompt_id) if prompt_id.strip() else None
    ctype = (video_file.content_type or "").lower()
    name = (video_file.filename or "").lower()
    ext = "mp4" if ("mp4" in ctype or name.endswith(".mp4")) else "webm" if ("webm" in ctype or name.endswith(".webm")) else None
    if ext is None:
        raise HTTPException(400, "video must be webm or mp4")
    y = None
    if audio_file is not None and audio_file.filename:
        y, sr_in = _decode_native(_read_upload(audio_file, MAX_AUDIO_BYTES, "audio"))
        limit = MAX_TAKE_S if pid else MAX_VIDEO_AUDIO_S
        if y.size / sr_in > limit:
            raise HTTPException(413, f"clip is {y.size / sr_in:.1f} s; the limit is {limit:.0f} s")
    ref = reference.strip() or (_prompt_text(lang, pid) if pid else "") or ""
    key = pid or f"free_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder = DATA / "video" / lang / condition
    folder.mkdir(parents=True, exist_ok=True)
    vpath = folder / f"{key}.{ext}"
    tmp = folder / f"{key}.{ext}.part"
    size = 0
    try:
        with tmp.open("wb") as f:
            while chunk := video_file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, f"video larger than {MAX_VIDEO_BYTES // (1024 * 1024)} MB")
                f.write(chunk)
        if size == 0:
            raise HTTPException(400, "empty video upload")
        with _lock:
            if pid:  # re-record overwrites the slot, whichever container was used before
                for other in ("webm", "mp4"):
                    if other != ext:
                        (folder / f"{key}.{other}").unlink(missing_ok=True)
            os.replace(tmp, vpath)
            if y is not None:
                _write_wav(folder / f"{key}.wav", _resample(y, sr_in, SR), SR)
            if ref:
                _sync_references(folder, key, ref)
    finally:
        tmp.unlink(missing_ok=True)
    res = {"path": _rel(vpath), "video_bytes": size}
    if y is not None:
        res |= {"audio_path": _rel(folder / f"{key}.wav"), **_stats(_resample(y, sr_in, SR), sr_in)}
    _log("video", lang=lang, condition=condition, **res)
    return res


# personalise + phrase-bank sessions (defined in record_sessions.py, which imports this module)
from ankahi.api import record_sessions  # noqa: E402

router.include_router(record_sessions.router)
