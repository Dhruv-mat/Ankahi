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


def test_token_required(client):
    assert client.get("/api/v1/record/prompts?lang=hi").status_code == 401
    assert client.get("/api/v1/record/status?lang=hi&condition=normal").status_code == 401
    r = client.post("/api/v1/record/take", data={}, files={"audio": ("a.wav", wav(1), "audio/wav")})
    assert r.status_code == 401
    assert client.get("/api/v1/record/session").status_code == 401
    assert client.get("/api/v1/record/prompts?lang=hi", headers=H).status_code == 200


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
    speech_thr = max(floor * 3, floor * 10 ** (6 / 20))
    silence_thr = max(floor * 2, floor * 10 ** (3 / 20))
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
    assert _ref_endpoint([floor * 2.9] * 300, dt, floor)[0] == "timeout"
