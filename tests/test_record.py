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
    assert client.get("/api/v1/record/prompts?lang=hi", headers=H).status_code == 200


def test_prompts(client):
    j = client.get("/api/v1/record/prompts?lang=hi", headers=H).json()
    assert len(j["prompts"]) == 12 or len(j["prompts"]) > 0
    assert "{PERSON}" in j["prompts"][10]["text"]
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
    assert r.status_code == 413 and "30" in r.json()["detail"]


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
