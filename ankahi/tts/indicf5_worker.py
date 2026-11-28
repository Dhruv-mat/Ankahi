"""IndicF5 worker. Runs under `.venv-indicf5` (NOT the main venv): a persistent process so the model loads once.

Protocol (UTF-8 JSON lines): one request per line on stdin, one response per line on stdout.
  {"id": 1, "op": "load"}                                    -> {"id": 1, "ok": true, "load_ms": ..., "device": "cuda"}
  {"id": 2, "op": "synth", "text": ..., "ref_audio_path": ..., "ref_text": ...}
        -> {"id": 2, "ok": true, "sr": 24000, "pcm16_b64": ..., "synth_ms": ..., "audio_s": ..., "peak_vram_mb": ...}
  {"id": 3, "op": "ping"} / {"id": 4, "op": "shutdown"}
Errors: {"id": n, "ok": false, "error": "..."}.

Rules: stdlib at import time only (the model stack is imported lazily in `load`); the protocol owns the real
stdout, everything else (library prints, tqdm) is sent to stderr; the reference is read from the given path on
every request and never cached; the HF token comes from the environment (or the repo .env) and is never printed.
This file must not import the `ankahi` package.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO_ID = "ai4bharat/IndicF5"
ROOT = Path(__file__).resolve().parents[2]
SR = 24000

_model = None
_device = "cpu"

# f5_tts writes a trimmed COPY of the reference voice to a temp file and never deletes it. Keep those copies in a
# private directory that is emptied after every request and removed on exit, so a revoked voice leaves nothing behind.
_TMP = tempfile.mkdtemp(prefix="ankahi_indicf5_")
tempfile.tempdir = _TMP
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)


def _clean_tmp() -> None:
    for p in Path(_TMP).iterdir():
        try:
            p.unlink() if p.is_file() else shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _soundfile_load(path, *args, **kwargs):
    """torchaudio>=2.9 load() needs torchcodec + FFmpeg shared DLLs; read WAV with soundfile instead."""
    import soundfile as sf
    import torch

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, channels)
    return torch.from_numpy(y.T.copy()), sr


def _hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
            tok = os.environ.get("HF_TOKEN")
        except ImportError:
            pass
    return tok or None


def load() -> dict:
    global _model, _device
    if _model is not None:
        return {"load_ms": 0.0, "device": _device, "already_loaded": True}
    t0 = time.perf_counter()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    import torchaudio
    from transformers import AutoModel

    torchaudio.load = _soundfile_load
    # the remote model code wraps both nets in torch.compile; on Windows (no triton/MSVC) fall back to eager
    torch._dynamo.config.suppress_errors = True
    token = _hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not set (IndicF5 is gated)")
    cache = os.environ.get("ANKAHI_HF_CACHE") or str(ROOT / "models" / "hf")
    model = AutoModel.from_pretrained(REPO_ID, trust_remote_code=True, token=token, cache_dir=cache)
    _device = "cuda" if torch.cuda.is_available() and os.environ.get("ANKAHI_DEVICE", "cuda") == "cuda" else "cpu"
    _model = model.to(_device)
    if _device == "cuda":
        torch.cuda.synchronize()
    return {"load_ms": round((time.perf_counter() - t0) * 1000, 1), "device": _device}


def synth(req: dict) -> dict:
    import numpy as np
    import torch

    text, ref_audio_path, ref_text = req.get("text", ""), req.get("ref_audio_path", ""), req.get("ref_text", "")
    if not text.strip():
        raise ValueError("text is empty")
    if not ref_text.strip():
        raise ValueError("ref_text is required by IndicF5")
    if not os.path.isfile(ref_audio_path):
        raise FileNotFoundError("reference audio not found")
    load()
    if _device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            audio = _model(text.strip(), ref_audio_path=ref_audio_path, ref_text=ref_text.strip())
    finally:
        _clean_tmp()
    if _device == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    audio = np.asarray(audio).reshape(-1)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    audio = np.clip(audio.astype(np.float32), -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2")
    out = {
        "sr": SR,
        "pcm16_b64": base64.b64encode(pcm.tobytes()).decode("ascii"),
        "synth_ms": round(ms, 1),
        "audio_s": round(len(pcm) / SR, 3),
    }
    if _device == "cuda":
        out["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out


def handle(req: dict) -> dict:
    op = req.get("op")
    if op == "ping":
        return {"loaded": _model is not None}
    if op == "load":
        return load()
    if op == "synth":
        return synth(req)
    raise ValueError(f"unknown op {op!r}")


def main() -> None:
    # Keep the protocol channel clean: take a private dup of stdout, point fd 1 and sys.stdout at stderr.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    def send(obj: dict) -> None:
        proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            if req.get("op") == "shutdown":
                send({"id": rid, "ok": True})
                return
            send({"id": rid, "ok": True, **handle(req)})
        except Exception as e:  # report and keep serving; the parent decides whether to restart
            traceback.print_exc(file=sys.stderr)
            send({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
