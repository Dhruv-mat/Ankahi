"""Speaker similarity: cosine of SpeechBrain ECAPA-TDNN embeddings (speechbrain/spkrec-ecapa-voxceleb).

Inputs may be a path, a 16 kHz mono float array, or an (array, sample_rate) tuple.
Runs on CPU by default (model is ~80 MB, keeps the shared GPU free); set ANKAHI_SIM_DEVICE=cuda
to override. Weights are copied (not symlinked) into models/speechbrain/ so it works on
Windows without Developer Mode (WinError 1314).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from ankahi import config

SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
SAVEDIR = config.MODELS / "speechbrain" / "spkrec-ecapa-voxceleb"
SR = 16000

_model = None
_lock = threading.Lock()

AudioIn = "str | Path | np.ndarray | tuple[np.ndarray, int]"


def _load():
    global _model
    with _lock:
        if _model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            device = os.getenv("ANKAHI_SIM_DEVICE", "cpu")
            _model = EncoderClassifier.from_hparams(
                source=SOURCE,
                savedir=str(SAVEDIR),
                run_opts={"device": device},
                local_strategy=LocalStrategy.COPY,
            )
            _model.eval()
    return _model


def to_16k(x) -> np.ndarray:
    """Path / array (assumed 16 kHz) / (array, sr) -> 16 kHz mono float32."""
    import librosa

    if isinstance(x, (str, Path)):
        import soundfile as sf

        y, sr = sf.read(str(x), dtype="float32", always_2d=False)
    elif isinstance(x, tuple):
        y, sr = np.asarray(x[0], dtype=np.float32), int(x[1])
    else:
        y, sr = np.asarray(x, dtype=np.float32), SR
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(y, dtype=np.float32)


def embed(x) -> np.ndarray:
    """L2-normalised 192-d ECAPA embedding."""
    import torch

    m = _load()
    y = to_16k(x)
    if len(y) < SR // 2:
        raise ValueError("audio too short for a speaker embedding (< 0.5 s)")
    with torch.inference_mode():
        e = m.encode_batch(torch.from_numpy(y).unsqueeze(0).to(m.device)).squeeze().float().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def similarity(ref_wav, synth_wav) -> float:
    """Cosine similarity in [-1, 1] between the two speakers' ECAPA embeddings."""
    return float(np.dot(embed(ref_wav), embed(synth_wav)))
