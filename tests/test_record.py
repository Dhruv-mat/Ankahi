"""Recording-mode endpoints, with all storage redirected to a tmp dir."""

from __future__ import annotations

import csv
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ankahi.api import main, record

H = {"Authorization": "Bearer tok"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ANKAHI_API_TOKEN", "tok")
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr(record, "DATA", tmp_path / "data")
    monkeypatch.setattr(record, "MANIFEST", tmp_path / "eval" / "manifest.csv")
    monkeypatch.setattr(record, "LOG", tmp_path / "logs" / "record.jsonl")
    monkeypatch.setattr(record, "PERSONAL_MANIFEST", tmp_path / "eval" / "personal_manifest.csv")
    monkeypatch.setattr(record, "PHRASE_MANIFEST", tmp_path / "eval" / "phrasebank_manifest.csv")
    monkeypatch.setenv("ANKAHI_WARMUP", "0")
    with TestClient(main.app) as c:
        yield c


def wav(seconds, sr=48000, channels=2, subtype="FLOAT", amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    y = amp * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    y = np.stack([y] * channels, axis=1) if channels > 1 else y
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def post_take(c, data=None, **form):
    f = {"lang": "en", "condition": "whisper", "prompt_id": "1", "reference": "I need water."} | form
    return c.post("/api/v1/record/take", headers=H, data=f, files={"audio": ("a.wav", data or wav(2), "audio/wav")})


def test_recording_is_admin_only(client):
    """Recording sessions are only reachable from the desktop itself, never through the tunnel."""
    pub = {"CF-Connecting-IP": "203.0.113.5"}
    assert client.get("/api/v1/record/prompts?lang=hi", headers=pub).status_code == 403
    assert client.get("/api/v1/record/status?lang=hi&condition=normal", headers=pub).status_code == 403
    r = client.post("/api/v1/record/take", data={}, files={"audio": ("a.wav", wav(1), "audio/wav")}, headers=pub)
    assert r.status_code == 403
    assert client.get("/api/v1/record/session", headers=pub).status_code == 403
    assert client.get("/api/v1/record/prompts?lang=hi").status_code == 200  # desktop


def test_prompts(client):
    j = client.get("/api/v1/record/prompts?lang=hi", headers=H).json()
    assert len(j["prompts"]) > 0
    first = j["prompts"][0]
    assert {"id", "text", "roman", "meaning"} <= set(first)
    assert first["roman"].isascii() and not first["text"].isascii()  # Roman shown, Devanagari hidden reference
    assert set(j["instructions"]) == {"normal", "whisper", "slurred"}


def test_take_saved_16k_mono(client, tmp_path):
    r = post_take(client)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["path"] == "data/clips/en/whisper/001.wav"
    assert j["sample_rate_in"] == 48000 and abs(j["duration_s"] - 2) < 0.01
    assert -12 < j["peak_dbfs"] < -9
    info = sf.info(str(tmp_path / j["path"]))
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    st = client.get("/api/v1/record/status?lang=en&condition=whisper", headers=H).json()
    assert [s["id"] for s in st["saved"]] == ["001"]


def test_references_and_manifest_overwrite(client, tmp_path):
    post_take(client, prompt_id="2", reference="B")
    post_take(client, prompt_id="1", reference="A")
    post_take(client, prompt_id="1", reference="A2")
    refs = (tmp_path / "data/clips/en/whisper/references.txt").read_text(encoding="utf-8")
    assert refs == "001\tA2\n002\tB\n"
    post_take(client, condition="normal", prompt_id="1", reference="N")
    with (tmp_path / "eval/manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = {r["path"]: r for r in csv.DictReader(f)}
    assert len(rows) == 3
    w = rows["data/clips/en/whisper/001.wav"]
    assert (w["reference"], w["speaker"], w["simulated"]) == ("A2", "dhruv", "yes")
    assert rows["data/clips/en/normal/001.wav"]["simulated"] == "no"
    assert (tmp_path / "logs/record.jsonl").exists()


def test_too_long_rejected(client):
    r = post_take(client, data=wav(31, sr=16000, channels=1, subtype="PCM_16"))
    assert r.status_code == 413 and "10" in r.json()["detail"]


@pytest.mark.parametrize("form", [{"lang": "fr"}, {"condition": "loud"}, {"prompt_id": "../1"},
                                  {"prompt_id": "abc"}, {"prompt_id": "0"}, {"prompt_id": ""}])
def test_bad_fields(client, form):
    assert post_take(client, **form).status_code == 400


def test_voice_ref(client, tmp_path):
    r = client.post("/api/v1/record/voice_ref", headers=H, data={"lang": "ta", "transcript": "vanakkam"},
                    files={"audio": ("a.wav", wav(25, sr=44100, channels=1, subtype="PCM_16"), "audio/wav")})
    assert r.status_code == 200, r.text
    j = r.json()
    a, b = tmp_path / j["path"], tmp_path / j["path_24k"]
    assert sf.info(str(a)).samplerate == 16000 and sf.info(str(b)).samplerate == 24000
    assert a.with_suffix(".txt").read_text(encoding="utf-8").strip() == "vanakkam"
    short = client.post("/api/v1/record/voice_ref", headers=H, data={"lang": "ta"},
                        files={"audio": ("a.wav", wav(5), "audio/wav")})
    assert short.status_code == 400
    r = client.post("/api/v1/record/voice_ref", headers=H, data={"lang": "hi", "transcript": "T", "roman": "Namaste"},
                    files={"audio": ("a.wav", wav(21, sr=16000, channels=1, subtype="PCM_16"), "audio/wav")})
    assert r.status_code == 200, r.text
    assert (tmp_path / r.json()["path"]).with_suffix(".roman.txt").read_text(encoding="utf-8").strip() == "Namaste"


def test_video(client, tmp_path):
    r = client.post("/api/v1/record/video", headers=H,
                    data={"lang": "en", "condition": "whisper", "prompt_id": "3", "reference": "Chest."},
                    files={"video": ("v.webm", b"\x1aE\xdf\xa3fakewebm", "video/webm"),
                           "audio": ("a.wav", wav(2), "audio/wav")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert (tmp_path / j["path"]).read_bytes().startswith(b"\x1aE")
    assert j["path"].endswith("video/en/whisper/003.webm")
    assert sf.info(str(tmp_path / j["audio_path"])).samplerate == 16000
    assert (tmp_path / "data/video/en/whisper/references.txt").read_text(encoding="utf-8") == "003\tChest.\n"


def test_session_plan(client):
    j = client.get("/api/v1/record/session", headers=H).json()
    t = j["takes"]
    assert len(t) == 60
    conds = ["normal", "whisper", "slurred"]
    expect = [(lang, c, str(n)) for lang in ("hi", "en") for n in range(1, 11) for c in conds]
    assert [(x["lang"], x["condition"], x["prompt_id"]) for x in t] == expect
    assert not t[0]["text"].isascii() and t[0]["roman"].isascii() and t[0]["meaning"]  # hi: Devanagari hidden, roman shown
    assert t[30]["text"] == t[30]["roman"] and t[30]["meaning"] == ""  # en
    assert [p["lang"] for p in j["paragraphs"]] == ["hi", "en"]
    assert all(p["roman"] and p["text"] for p in j["paragraphs"])


def test_guided_take_and_video_same_nnn(client, tmp_path):
    plan = client.get("/api/v1/record/session", headers=H).json()["takes"][1]  # hi 01 whisper
    form = {"lang": plan["lang"], "condition": plan["condition"], "prompt_id": plan["prompt_id"], "reference": plan["text"]}
    assert client.post("/api/v1/record/take", headers=H, data=form,
                       files={"audio": ("a.wav", wav(2), "audio/wav")}).status_code == 200
    r = client.post("/api/v1/record/video", headers=H, data=form,  # audio part optional
                    files={"video": ("v.webm", b"fakewebm", "video/webm")})
    assert r.status_code == 200, r.text
    assert r.json()["path"] == "data/video/hi/whisper/001.webm"
    refs = (tmp_path / "data/clips/hi/whisper/references.txt").read_text(encoding="utf-8")
    assert refs == "001" + chr(9) + plan["text"] + chr(10) and not plan["text"].isascii()
    assert (tmp_path / "data/clips/hi/whisper/001.wav").exists()


# ---- Python reference of web/src/endpoint.ts (documents the thresholds; keep in sync)
def _ref_endpoint(rms, dt, floor):
    speech_thr = floor * 10 ** (6 / 20)
    silence_thr = floor * 10 ** (3.5 / 20)
    t = run = silent = 0.0
    run_start = onset = last_loud = None
    for r in rms:
        t += dt
        if onset is None:
            if r > speech_thr:
                run_start = t - dt if run_start is None else run_start
                run += dt
                if run >= 0.15:
                    onset, last_loud = run_start, t
            else:
                run, run_start = 0.0, None
        elif r >= silence_thr:
            silent, last_loud = 0.0, t
        else:
            silent += dt
            if silent >= 1.0:
                return "done", onset, last_loud
        if t >= 8.0:
            return ("timeout" if onset is None else "done"), onset, last_loud
    return "waiting" if onset is None else "speaking", onset, last_loud


def test_endpoint_reference_whisper():
    dt, floor = 0.0427, 0.001
    quiet = [floor] * 20
    whisper = [floor * 4] * 12  # about 12 dB over the floor, 0.5 s
    state, onset, last = _ref_endpoint(quiet + whisper + quiet, dt, floor)
    assert state == "speaking"  # 0.85 s of silence after speech is not enough
    state, onset, last = _ref_endpoint(quiet + whisper + quiet * 2, dt, floor)
    assert state == "done" and abs(onset - 20 * dt) < 1e-6 and abs(last - 32 * dt) < 1e-6
    # a blip shorter than 150 ms is not speech; never speaking times out at 8 s
    assert _ref_endpoint(quiet + [floor * 4] * 2 + [floor] * 300, dt, floor)[0] == "timeout"
    # just under 3x the floor is not speech
    assert _ref_endpoint([floor * 1.9] * 300, dt, floor)[0] == "timeout"


# ---------------------------------------------------------------- personalise + phrase bank

R = "/api/v1/record"
WEBM = b"\x1a\x45\xdf\xa3" + b"x" * 500


def _plan(c, **q):
    return c.get(f"{R}/personal/session", headers=H, params=q).json()


def _rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_new_endpoints_are_admin_only(client):
    pub = {"CF-Connecting-IP": "203.0.113.5"}
    for path in ("personal/session", "personal/status", "phrasebank/session", "phrasebank/status"):
        assert client.get(f"{R}/{path}", headers=pub).status_code == 403, path
    r = client.post(f"{R}/personal/take", data={}, files={"audio": ("a.wav", wav(1), "audio/wav")}, headers=pub)
    assert r.status_code == 403


def test_personal_session_shape(client):
    j = _plan(client, name="Dhruv Mathur", family="Mummy, Priya", mix="Hindi + English")
    takes = j["takes"]
    assert len(takes) == 150 and [t["n"] for t in takes] == list(range(1, 151))
    langs = [t["lang"] for t in takes]
    assert langs.count("hi") == 75 and langs.count("en") == 75
    assert j["style"] == "mumbled"
    hi = [t for t in takes if t["lang"] == "hi" and not t["has_name"]]
    assert all(t["roman"].isascii() and not t["text"].isascii() and t["meaning"] for t in hi)  # Roman shown, Devanagari reference
    assert all(t["text"].isascii() for t in takes if t["lang"] == "en")
    cats = {t["category"] for t in takes}
    assert cats == {"introductions", "needs", "feelings", "questions", "numbers & times", "names"}
    assert all(4 <= len(t["roman"].split()) <= 12 for t in takes)
    test = [t for t in takes if t["split"] == "test"]
    assert len(test) == 30 and {t["split"] for t in takes} == {"train", "test"}
    assert sum(t["lang"] == "hi" for t in test) == 15
    assert {t["category"] for t in test} == cats  # stratified: every category is held out


def test_name_templates_filled(client):
    j = _plan(client, name="Dhruv Mathur", family="Priya, Karan")
    named = [t for t in j["takes"] if t["has_name"]]
    assert not any("{" in t["text"] + t["roman"] + t["meaning"] for t in named)
    en = " ".join(t["text"] for t in named if t["lang"] == "en")
    assert "Dhruv" in en and "Priya" in en and "Karan" in en
    hi = [t for t in named if t["lang"] == "hi"]
    assert any("ध्रुव" in t["text"] for t in hi)  # Hindi reference is Devanagari for known names
    assert all(t["roman"].isascii() for t in hi)
    d = _plan(client)  # defaults when the setup fields are empty
    assert any("Mummy" in t["text"] for t in d["takes"] if t["lang"] == "en" and t["has_name"])
    x = _plan(client, name="{F1}|<b>", family="A{N},B")  # braces / pipes in names cannot reach the text
    assert not any("{" in t["text"] for t in x["takes"])


def test_phrasebank_session_shape(client):
    j = client.get(f"{R}/phrasebank/session", headers=H, params={"name": "Dhruv", "family": "Mummy,Papa"}).json()
    assert len(j["takes"]) == 60 and j["phrases"] == 30
    assert [(t["phrase_id"], t["take"]) for t in j["takes"][:4]] == [("pb01", 1), ("pb01", 2), ("pb02", 1), ("pb02", 2)]
    assert {t["style"] for t in j["takes"]} == {"mumbled"}
    assert {t["lang"] for t in j["takes"]} == {"hi", "en"}
    texts = {t["text"] for t in j["takes"]}
    assert "Hello, my name is Dhruv Mathur" in texts and "मुझे पानी चाहिए" in texts and not any("{" in t for t in texts)


def test_personal_take_storage_and_manifest(client, tmp_path):
    takes = _plan(client, name="Dhruv", family="Mummy,Papa")["takes"]
    hi = next(t for t in takes if t["lang"] == "hi" and not t["has_name"])
    data = {"lang": "hi", "n": str(hi["n"]), "roman": hi["roman"], "face_ratio": "0.93", "name": "Dhruv", "family": "Mummy,Papa",
            "mix": "Hindi + English"}
    r = client.post(f"{R}/personal/take", headers=H, data=data,
                    files={"audio": ("a.wav", wav(2.5), "audio/wav"), "video": ("t.webm", WEBM, "video/webm")})
    assert r.status_code == 200, r.text
    j = r.json()
    nnn = f"{hi['n']:03d}"
    assert j["path"] == f"data/personal/hi/{nnn}.wav" and j["video_path"] == f"data/personal/hi/{nnn}.webm"
    folder = tmp_path / "data" / "personal" / "hi"
    info = sf.info(str(folder / f"{nnn}.wav"))
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert sf.info(str(folder / f"{nnn}_native.wav")).samplerate == 48000
    assert (folder / f"{nnn}.webm").read_bytes() == WEBM
    refs = (folder / "references.txt").read_text(encoding="utf-8")  # Devanagari reference, not the Roman display form
    assert refs == f"{nnn}\t{hi['text']}\n" and not hi["text"].isascii()
    rows = _rows(tmp_path / "eval" / "personal_manifest.csv")
    assert len(rows) == 1
    row = rows[0]
    assert row["path"] == j["path"] and row["video_path"] == j["video_path"] and row["lang"] == "hi"
    assert row["sentence_id"] == hi["sentence_id"] and row["reference"] == hi["text"] and row["roman"] == hi["roman"]
    assert row["has_name"] == "no" and row["face_in_frame"] == "0.930" and row["style"] == "mumbled"
    st = client.get(f"{R}/personal/status", headers=H).json()["saved"]  # feeds the resume logic
    assert st == [{"key": f"p:{hi['n']}", "n": hi["n"], "lang": "hi", "duration_s": 2.5}]
    client.post(f"{R}/personal/take", headers=H, data=data, files={"audio": ("a.wav", wav(1.5), "audio/wav")})
    rows = _rows(tmp_path / "eval" / "personal_manifest.csv")  # re-recording overwrites the slot
    assert len(rows) == 1 and rows[0]["duration_s"] == "1.5"


def test_personal_take_named_reference_in_manifest(client, tmp_path):
    takes = _plan(client, name="Dhruv", family="Priya,Karan")["takes"]
    t = next(t for t in takes if t["lang"] == "hi" and t["has_name"])
    r = client.post(f"{R}/personal/take", headers=H, data={"lang": "hi", "n": str(t["n"]), "name": "Dhruv", "family": "Priya,Karan"},
                    files={"audio": ("a.wav", wav(1), "audio/wav")})
    assert r.status_code == 200, r.text
    row = _rows(tmp_path / "eval" / "personal_manifest.csv")[0]
    assert row["has_name"] == "yes" and row["reference"] == t["text"] and "{" not in row["reference"]


def test_personal_take_validation(client):
    en = next(t for t in _plan(client)["takes"] if t["lang"] == "en")
    f = {"audio": ("a.wav", wav(1), "audio/wav")}
    url = f"{R}/personal/take"
    assert client.post(url, headers=H, data={"lang": "hi", "n": str(en["n"])}, files=f).status_code == 400  # wrong language
    assert client.post(url, headers=H, data={"lang": "en", "n": "0"}, files=f).status_code == 400
    assert client.post(url, headers=H, data={"lang": "en", "n": "999"}, files=f).status_code == 400
    assert client.post(url, headers=H, data={"lang": "xx", "n": "1"}, files=f).status_code == 400
    long = {"audio": ("a.wav", wav(11), "audio/wav")}
    assert client.post(url, headers=H, data={"lang": "en", "n": str(en["n"])}, files=long).status_code == 413
    bad = {"audio": ("a.wav", wav(1), "audio/wav"), "video": ("t.avi", b"zzzz", "video/avi")}
    assert client.post(url, headers=H, data={"lang": "en", "n": str(en["n"])}, files=bad).status_code == 400


def test_phrasebank_take_two_takes(client, tmp_path):
    base = {"lang": "en", "phrase_id": "pb21", "style": "mumbled", "name": "Dhruv", "family": "Mummy,Papa"}
    for take in (1, 2):
        r = client.post(f"{R}/phrasebank/take", headers=H, data=base | {"take": str(take), "face_ratio": "0.5"},
                        files={"audio": ("a.wav", wav(2), "audio/wav"), "video": ("t.webm", WEBM, "video/webm")})
        assert r.status_code == 200, r.text
        assert r.json()["path"] == f"data/phrasebank/pb21/take{take}.wav"
        assert (tmp_path / "data" / "phrasebank" / "pb21" / f"take{take}.webm").exists()
    rows = _rows(tmp_path / "eval" / "phrasebank_manifest.csv")
    assert sorted(r["take"] for r in rows) == ["1", "2"] and {r["style"] for r in rows} == {"mumbled"}
    assert all(r["reference"] == "Turn on the fan" and r["phrase_id"] == "pb21" and r["face_in_frame"] == "0.500" for r in rows)
    assert {r["simulated"] for r in rows} == {"yes"}
    saved = client.get(f"{R}/phrasebank/status", headers=H).json()["saved"]
    assert {s["key"] for s in saved} == {"b:pb21/take1", "b:pb21/take2"}


def test_phrasebank_take_validation(client):
    f = {"audio": ("a.wav", wav(1), "audio/wav")}
    ok = {"lang": "en", "phrase_id": "pb21", "style": "mumbled", "take": "1"}
    url = f"{R}/phrasebank/take"
    assert client.post(url, headers=H, data=ok | {"style": "slurred"}, files=f).status_code == 400
    assert client.post(url, headers=H, data=ok | {"take": "3"}, files=f).status_code == 400
    assert client.post(url, headers=H, data=ok | {"phrase_id": "../x"}, files=f).status_code == 400
    assert client.post(url, headers=H, data=ok | {"phrase_id": "pb99"}, files=f).status_code == 400
    assert client.post(url, headers=H, data=ok | {"lang": "hi"}, files=f).status_code == 400  # pb21 is English
    assert client.post(url, headers=H, data=ok, files=f).status_code == 200


def test_phrasebank_hindi_reference_is_devanagari(client, tmp_path):
    takes = client.get(f"{R}/phrasebank/session", headers=H).json()["takes"]
    ph = next(t for t in takes if t["lang"] == "hi" and t["take"] == 1)
    assert ph["roman"].isascii() and not ph["text"].isascii()
    r = client.post(f"{R}/phrasebank/take", headers=H, data={"lang": "hi", "phrase_id": ph["phrase_id"], "take": "2", "roman": ph["roman"]},
                    files={"audio": ("a.wav", wav(1), "audio/wav")})
    assert r.status_code == 200, r.text
    row = _rows(tmp_path / "eval" / "phrasebank_manifest.csv")[0]
    assert row["reference"] == ph["text"] and row["roman"] == ph["roman"]


def test_personal_csvs_consistent():
    rows = _rows(record.PERSONAL_CSV)
    assert list(rows[0]) == ["id", "lang", "text", "roman", "meaning", "category", "has_name", "split"]
    assert len(rows) == 150 and len({r["id"] for r in rows}) == 150
    assert sum(r["split"] == "test" for r in rows) == 30
    for r in rows:
        assert r["roman"].isascii(), r["id"]
        if r["lang"] == "hi":
            assert not r["text"].isascii() and r["meaning"], r["id"]
    pb = _rows(record.PHRASE_CSV)
    assert len(pb) == 30 and sum(r["lang"] == "hi" for r in pb) == 22
    assert all(r["lang"] == "en" or not r["text"].isascii() for r in pb)


def test_combined_flow_is_210_unique_takes(client):
    p = _plan(client)["takes"]
    b = client.get(f"{R}/phrasebank/session", headers=H).json()["takes"]
    keys = [f"p:{t['n']}" for t in p] + [f"b:{t['phrase_id']}/take{t['take']}" for t in b]
    assert len(keys) == 210 and len(set(keys)) == 210 and keys[0] == "p:1" and keys[150] == "b:pb01/take1" and keys[-1] == "b:pb30/take2"
