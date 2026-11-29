"""Personalise + phrase-bank guided sessions (included into the token-protected /record router).

    data/personal/{lang}/NNN.wav (16 kHz mono) + NNN_native.wav + NNN.{webm|mp4} + references.txt
        + eval/personal_manifest.csv   (path, video_path, lang, sentence_id, reference, has_name, ...)
    data/phrasebank/{phrase_id}/take{1,2}.wav + take{k}_native.wav + take{k}.{webm|mp4} + references.txt
        + eval/phrasebank_manifest.csv
Both manifests and data/ are gitignored (they hold names and family names).
The reference is the Devanagari (hi) or English text; the Roman form is display-only (manifest column `roman`).
"""

from __future__ import annotations

import csv
import math
import os
import random
import re
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from ankahi.api import record as rec

router = APIRouter()

PERSONAL_STYLE = "mumbled"
PHRASE_STYLE = "mumbled"
PHRASE_TAKES = (1, 2)  # stored as take1/take2 (user chose 2 takes per phrase, 29 Nov)
PERSONAL_TARGET_MIN = (10, 15)
DEFAULT_FAMILY = ("Mummy", "Papa")
DEVA_NAMES = {  # Roman name -> Devanagari, so Hindi references stay in one script. Unknown names stay Roman.
    "dhruv": "ध्रुव", "mathur": "माथुर", "mummy": "मम्मी", "papa": "पापा", "mom": "मॉम", "dad": "डैड", "maa": "माँ",
    "didi": "दीदी", "bhaiya": "भैया", "dadi": "दादी", "dada": "दादा", "nani": "नानी", "nana": "नाना",
    "priya": "प्रिया", "rahul": "राहुल", "neha": "नेहा", "anjali": "अंजलि", "kavita": "कविता", "sunita": "सुनीता",
    "simran": "सिमरन", "arjun": "अर्जुन", "amit": "अमित", "rohit": "रोहित", "ravi": "रवि", "anita": "अनीता",
    "sita": "सीता", "geeta": "गीता", "pooja": "पूजा", "ritu": "रितु", "sneha": "स्नेहा", "aman": "अमन",
    "rajesh": "राजेश", "suresh": "सुरेश", "ramesh": "रमेश", "mohan": "मोहन", "sanjay": "संजय", "vikram": "विक्रम",
    "deepak": "दीपक", "manish": "मनीष", "nikhil": "निखिल", "aarav": "आरव", "aditi": "अदिति", "kiran": "किरण",
    "meera": "मीरा", "radha": "राधा", "shreya": "श्रेया", "tanvi": "तन्वी", "karan": "करण", "varun": "वरुण",
    "ankit": "अंकित", "saurabh": "सौरभ", "vandana": "वंदना", "seema": "सीमा", "rekha": "रेखा", "nisha": "निशा",
}
_PHRASE_ID = re.compile(r"^pb\d{2,3}$")
_BAD = set('{}|\\/<>"')


def _clean_name(v: str) -> str:
    v = "".join(ch for ch in (v or "") if ch.isprintable() and ch not in _BAD)
    return " ".join(v.split())[:30]


def setup_names(name: str = "", family: str = "") -> dict:
    """{NF} = full name, {N} = first word of the name; {F1}/{F2} = family names (defaults Mummy/Papa)."""
    n = _clean_name(name)
    fam = [f for f in (_clean_name(x) for x in (family or "").split(",")) if f][:6] or list(DEFAULT_FAMILY)
    f2 = fam[1] if len(fam) > 1 else (DEFAULT_FAMILY[1] if fam[0] == DEFAULT_FAMILY[0] else fam[0])
    return {"NF": n or "Dhruv Mathur", "N": n.split(" ")[0] if n else "Dhruv", "F1": fam[0], "F2": f2}


def _deva(name: str) -> str:
    return " ".join(DEVA_NAMES.get(w.lower(), w) for w in name.split(" "))


def fill(text: str, setup: dict, deva: bool = False) -> str:
    for k, v in setup.items():
        text = text.replace("{" + k + "}", _deva(v) if deva else v)
    return text


def _csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def personal_plan(setup: dict) -> list[dict]:
    """150 takes in a fixed (seeded) mixed order; n = position, so n is a stable id across sessions."""
    rows = _csv_rows(rec.PERSONAL_CSV)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["id"])
    random.Random(20261128).shuffle(order)
    plan = []
    for n, i in enumerate(order, 1):
        r = rows[i]
        named = r["has_name"].strip().lower() == "yes"
        plan.append({
            "n": n, "sentence_id": r["id"], "lang": r["lang"], "category": r["category"], "has_name": named, "split": r.get("split", ""),
            "text": fill(r["text"], setup, deva=r["lang"] == "hi") if named else r["text"],
            "roman": fill(r["roman"], setup) if named else r["roman"],
            "meaning": fill(r["meaning"], setup) if named else r["meaning"],
        })
    return plan


def phrase_rows(setup: dict) -> list[dict]:
    out = []
    for r in _csv_rows(rec.PHRASE_CSV):
        out.append({
            "phrase_id": r["id"], "lang": r["lang"], "has_name": "{" in r["text"],
            "text": fill(r["text"], setup, deva=r["lang"] == "hi"), "roman": fill(r["roman"], setup),
            "meaning": fill(r["meaning"], setup),
        })
    return out


@router.get("/personal/session")
def personal_session(name: str = Query(""), family: str = Query(""), mix: str = Query("")):
    plan = personal_plan(setup_names(name, family))
    return {"takes": plan, "style": PERSONAL_STYLE, "target_minutes": list(PERSONAL_TARGET_MIN), "language_mix": mix.strip()[:60]}


@router.get("/phrasebank/session")
def phrasebank_session(name: str = Query(""), family: str = Query(""), mix: str = Query("")):
    """30 phrases x 2 mumbled takes (with real lip movement), the takes of one phrase back to back."""
    takes = [{**p, "style": PHRASE_STYLE, "take": k} for p in phrase_rows(setup_names(name, family)) for k in PHRASE_TAKES]
    return {"takes": takes, "styles": [PHRASE_STYLE], "phrases": len({t["phrase_id"] for t in takes})}


def _duration(p: Path) -> float | None:
    import soundfile as sf

    try:
        return round(sf.info(str(p)).duration, 2)
    except Exception:  # noqa: BLE001
        return None


@router.get("/personal/status")
def personal_status():
    saved = []
    for lang in rec.SESSION_LANGS:
        for p in sorted((rec.DATA / "personal" / lang).glob("[0-9][0-9][0-9].wav")):
            saved.append({"key": f"p:{int(p.stem)}", "n": int(p.stem), "lang": lang, "duration_s": _duration(p)})
    return {"saved": saved}


@router.get("/phrasebank/status")
def phrasebank_status():
    saved = []
    for p in sorted((rec.DATA / "phrasebank").glob("*/*.wav")):
        if re.fullmatch(r"take[123]", p.stem) and _PHRASE_ID.match(p.parent.name):
            saved.append({"key": f"b:{p.parent.name}/{p.stem}", "phrase_id": p.parent.name, "take": int(p.stem[4:]),
                          "style": PHRASE_STYLE, "duration_s": _duration(p)})
    return {"saved": saved}


def _face_ratio(v: str) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return ""
    return f"{min(1.0, max(0.0, x)):.3f}" if math.isfinite(x) else ""


def _store_take(folder: Path, stem: str, audio_file: UploadFile, video_file: UploadFile | None) -> dict:
    """Validate + store audio (16 kHz mono PCM_16 `stem.wav`, native-rate copy `stem_native.wav`) and optional video."""
    y, sr_in = rec._decode_native(rec._read_upload(audio_file, rec.MAX_AUDIO_BYTES, "audio"))
    dur = y.size / sr_in
    if dur > rec.MAX_TAKE_S:
        raise HTTPException(413, f"take is {dur:.1f} s; the limit is {rec.MAX_TAKE_S:.0f} s. Record it again, shorter.")
    y16 = rec._resample(y, sr_in, rec.SR)
    ext = None
    if video_file is not None and video_file.filename:
        ctype = (video_file.content_type or "").lower()
        name = (video_file.filename or "").lower()
        ext = "mp4" if ("mp4" in ctype or name.endswith(".mp4")) else "webm" if ("webm" in ctype or name.endswith(".webm")) else None
        if ext is None:
            raise HTTPException(400, "video must be webm or mp4")
    folder.mkdir(parents=True, exist_ok=True)
    vpath, tmp, size = None, None, 0
    try:
        if ext:
            vpath, tmp = folder / f"{stem}.{ext}", folder / f"{stem}.{ext}.part"
            with tmp.open("wb") as f:
                while chunk := video_file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > rec.MAX_VIDEO_BYTES:
                        raise HTTPException(413, f"video larger than {rec.MAX_VIDEO_BYTES // (1024 * 1024)} MB")
                    f.write(chunk)
            if size == 0:
                vpath = None
        with rec._lock:
            rec._write_wav(folder / f"{stem}.wav", y16, rec.SR)
            rec._write_wav(folder / f"{stem}_native.wav", y, sr_in)
            if vpath is not None:
                for other in ("webm", "mp4"):
                    if other != ext:
                        (folder / f"{stem}.{other}").unlink(missing_ok=True)
                os.replace(tmp, vpath)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {"wav": folder / f"{stem}.wav", "video": vpath, "video_bytes": size, "y16": y16, "sr_in": sr_in}


PERSONAL_FIELDS = ["path", "video_path", "lang", "sentence_id", "reference", "has_name", "roman", "style", "simulated",
                   "speaker", "face_in_frame", "language_mix", "duration_s"]
PHRASE_FIELDS = ["path", "video_path", "lang", "phrase_id", "style", "take", "reference", "has_name", "roman", "simulated",
                 "speaker", "face_in_frame", "duration_s"]


def _result(st: dict) -> dict:
    return {"path": rec._rel(st["wav"]), "video_path": rec._rel(st["video"]) if st["video"] else None,
            "video_bytes": st["video_bytes"], **rec._stats(st["y16"], st["sr_in"])}


@router.post("/personal/take")
def personal_take(
    audio_file: UploadFile = File(..., alias="audio"),
    video_file: UploadFile | None = File(None, alias="video"),
    lang: str = Form(...),
    n: str = Form(...),
    reference: str = Form(""),
    roman: str = Form(""),
    face_ratio: str = Form(""),
    name: str = Form(""),
    family: str = Form(""),
    mix: str = Form(""),
):
    """One mumbled read of personalise sentence n. Reference = the Devanagari/English text, not the Roman display form."""
    rec._lang(lang)
    nid = rec._pid(n)
    t = {x["n"]: x for x in personal_plan(setup_names(name, family))}.get(int(nid))
    if t is None or t["lang"] != lang:
        raise HTTPException(400, f"take {nid} is not a {lang} sentence of the personalise session")
    ref = reference.strip() or t["text"]
    folder = rec.DATA / "personal" / lang
    st = _store_take(folder, nid, audio_file, video_file)
    with rec._lock:
        rec._sync_references(folder, nid, ref)
        rec._upsert_csv(rec.PERSONAL_MANIFEST, PERSONAL_FIELDS, {
            "path": rec._rel(st["wav"]), "video_path": rec._rel(st["video"]) if st["video"] else "", "lang": lang,
            "sentence_id": t["sentence_id"], "reference": " ".join(ref.split()), "has_name": "yes" if t["has_name"] else "no",
            "roman": roman.strip() or t["roman"], "style": PERSONAL_STYLE, "simulated": "yes", "speaker": rec.SPEAKER,
            "face_in_frame": _face_ratio(face_ratio), "language_mix": mix.strip()[:60], "duration_s": round(st["y16"].size / rec.SR, 2),
        })
    res = _result(st)
    rec._log("personal_take", lang=lang, n=nid, sentence_id=t["sentence_id"], **res)
    return res


@router.post("/phrasebank/take")
def phrasebank_take(
    audio_file: UploadFile = File(..., alias="audio"),
    video_file: UploadFile | None = File(None, alias="video"),
    lang: str = Form(...),
    phrase_id: str = Form(...),
    take: int = Form(...),
    style: str = Form(PHRASE_STYLE),
    reference: str = Form(""),
    roman: str = Form(""),
    face_ratio: str = Form(""),
    name: str = Form(""),
    family: str = Form(""),
):
    """One mumbled take (1-2) of one phrase-bank phrase."""
    rec._lang(lang)
    if style != PHRASE_STYLE:
        raise HTTPException(400, f"style must be {PHRASE_STYLE!r}")
    if take not in PHRASE_TAKES:
        raise HTTPException(400, "take must be 1 or 2")
    pid = (phrase_id or "").strip()
    if not _PHRASE_ID.match(pid):
        raise HTTPException(400, "phrase_id must look like pb01")
    phrase = {p["phrase_id"]: p for p in phrase_rows(setup_names(name, family))}.get(pid)
    if phrase is None or phrase["lang"] != lang:
        raise HTTPException(400, f"{pid} is not a {lang} phrase")
    ref = reference.strip() or phrase["text"]
    folder = rec.DATA / "phrasebank" / pid
    stem = f"take{take}"
    st = _store_take(folder, stem, audio_file, video_file)
    with rec._lock:
        rec._sync_references(folder, stem, ref)
        rec._upsert_csv(rec.PHRASE_MANIFEST, PHRASE_FIELDS, {
            "path": rec._rel(st["wav"]), "video_path": rec._rel(st["video"]) if st["video"] else "", "lang": lang,
            "phrase_id": pid, "style": style, "take": take, "reference": " ".join(ref.split()),
            "has_name": "yes" if phrase["has_name"] else "no", "roman": roman.strip() or phrase["roman"],
            "simulated": "yes", "speaker": rec.SPEAKER,
            "face_in_frame": _face_ratio(face_ratio), "duration_s": round(st["y16"].size / rec.SR, 2),
        })
    res = _result(st)
    rec._log("phrasebank_take", lang=lang, phrase_id=pid, style=style, take=take, **res)
    return res
