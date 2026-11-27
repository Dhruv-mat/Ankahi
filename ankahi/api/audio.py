"""Upload decoding: wav/webm/ogg/mp3 bytes -> mono float32 at a target rate.

ffmpeg (on PATH) handles every container; if it is missing, WAV/FLAC/OGG still decode via
soundfile + librosa. The decode is capped slightly above the limit so oversized uploads are
detected without decoding the whole file.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np

SR = 16000
MAX_SECONDS = 30.0
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_TOLERANCE_S = 0.25  # MediaRecorder chunks can overshoot slightly


class AudioError(ValueError):
    """Undecodable or empty audio (HTTP 400)."""


class AudioTooLong(ValueError):
    """Longer than the allowed duration (HTTP 413)."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg_decode(data: bytes, sr: int, cap_s: float) -> np.ndarray:
    # Temp file instead of a pipe: some webm/mp4 files need seeking.
    fd, path = tempfile.mkstemp(suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", path, "-t", f"{cap_s:.2f}", "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if proc.returncode != 0:
        raise AudioError(f"could not decode audio: {proc.stderr.decode('utf-8', 'replace')[:200]}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def _soundfile_decode(data: bytes, sr: int) -> np.ndarray:
    import soundfile as sf

    try:
        y, in_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - soundfile raises several types
        raise AudioError(f"could not decode audio (install ffmpeg for webm): {e}") from e
    y = y.mean(axis=1)
    if in_sr != sr:
        import librosa

        y = librosa.resample(y, orig_sr=in_sr, target_sr=sr)
    return np.ascontiguousarray(y, dtype=np.float32)


def decode(data: bytes, sr: int = SR, max_seconds: float | None = MAX_SECONDS) -> np.ndarray:
    """Decode any supported container to mono float32 at `sr`. Raises AudioError / AudioTooLong."""
    if not data:
        raise AudioError("empty audio upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioTooLong(f"upload larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    cap = (max_seconds + 1.0) if max_seconds else 3600.0
    y = _ffmpeg_decode(data, sr, cap) if ffmpeg_available() else _soundfile_decode(data, sr)
    if y.size == 0:
        raise AudioError("audio decoded to zero samples")
    if not np.isfinite(y).all():
        raise AudioError("audio contains NaN/inf")
    dur = y.size / sr
    if max_seconds and dur > max_seconds + _TOLERANCE_S:
        raise AudioTooLong(f"audio is {dur:.1f} s; the limit is {max_seconds:.0f} s")
    if max_seconds and dur > max_seconds:
        y = y[: int(max_seconds * sr)]
    return y


def to_wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
