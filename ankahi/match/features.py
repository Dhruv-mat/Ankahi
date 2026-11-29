"""Feature extraction for phrase matching.

Audio : microsoft/wavlm-base-plus (MIT, ~95M params) hidden states from one middle layer, on the
        VAD-trimmed clip, 50 fps pooled to 25 fps. CPU by default (the GPU is shared with Vaani
        training + the live backend); ANKAHI_MATCH_DEVICE=cuda to move it.
Visual: Auto-AVSR VSR encoder features (T x 768, 25 fps) from the WSL worker
        (ankahi.visual.avsr_client), trimmed to the audio speech span when audio is available.
Frames are mean-normalised per utterance (CMN) before DTW; the mean-pool embedding is the mean of
the raw (trimmed) frames and is centred on the bank mean at scoring time.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ankahi.asr.vad import speech_span
from ankahi.match.fusion import audio_quality

SR = 16000
WAVLM_ID = os.environ.get("ANKAHI_MATCH_MODEL", "microsoft/wavlm-base-plus")
LAYER = int(os.environ.get("ANKAHI_MATCH_LAYER", "9"))  # chosen on the pilot sweep (docs/match-notes.md)
VIDEO_FPS = 25.0

_lock = threading.Lock()
_model = None


@dataclass
class Feats:
    a_frames: np.ndarray | None = None  # T x D float16, 25 fps, CMN applied
    a_mean: np.ndarray | None = None  # D float32
    v_frames: np.ndarray | None = None
    v_mean: np.ndarray | None = None
    q_a: float = 1.0  # audio quality in [0, 1]
    r_v: float = 0.0  # visual reliability in [0, 1]
    info: dict = field(default_factory=dict)


def load_audio(path: str | os.PathLike) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        import librosa

        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a.astype(np.float32)


def _get_model():
    global _model
    with _lock:
        if _model is None:
            import torch
            from transformers import AutoFeatureExtractor, WavLMModel

            dev = os.environ.get("ANKAHI_MATCH_DEVICE", "cpu")
            fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
            m = WavLMModel.from_pretrained(WAVLM_ID).eval().to(dev)
            _model = (fe, m, dev, torch)
    return _model


def pool2(x: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    return x[: 2 * n].reshape(n, 2, -1).mean(axis=1) if n else x


def wavlm_layers(audio: np.ndarray, layers: list[int]) -> dict[int, np.ndarray]:
    """{layer: T x 768 float32 at 25 fps} for a 16 kHz clip."""
    fe, m, dev, torch = _get_model()
    inp = fe(audio, sampling_rate=SR, return_tensors="pt")
    with torch.inference_mode():
        hs = m(inp.input_values.to(dev), output_hidden_states=True).hidden_states
    return {l: pool2(hs[l][0].float().cpu().numpy()) for l in layers}


def trim(audio: np.ndarray, sr: int = SR) -> tuple[np.ndarray, tuple[float, float] | None]:
    span = speech_span(audio, sr) if sr == SR else None
    if span is None:
        return audio, None
    return audio[int(span[0] * sr): int(span[1] * sr)], span


FRAME_MASK = os.environ.get("ANKAHI_MATCH_MASK", "1") != "0"
NORM = os.environ.get("ANKAHI_MATCH_NORM", "cmn")  # "cmn" | "cmvn" | "none"


def speech_frames(seg: np.ndarray, n: int, hop: int = 640) -> np.ndarray:
    """Boolean mask over n 40 ms frames: level above max(floor + 7 dB, peak - 35 dB) (as ankahi.asr.vad)."""
    m = min(n, seg.size // hop)
    if m < 5:
        return np.ones(n, bool)
    x = seg[: m * hop].reshape(m, hop).astype(np.float64)
    db = 20 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-10)
    thr = max(np.percentile(db, 10) + 7.0, np.percentile(db, 95) - 35.0)
    keep = np.zeros(n, bool)
    keep[:m] = db > thr
    return keep if keep.sum() >= 5 else np.ones(n, bool)


def cmn(x: np.ndarray, mode: str | None = None) -> np.ndarray:
    mode = mode or NORM
    if mode == "none":
        return x.astype(np.float16)
    y = x - x.mean(axis=0, keepdims=True)
    if mode == "cmvn":
        y = y / (x.std(axis=0, keepdims=True) + 1e-5)
    return y.astype(np.float16)


def trim_visual(v: np.ndarray, span: tuple[float, float] | None, fps: float = VIDEO_FPS) -> np.ndarray:
    if span is None:
        return v
    a, b = int(span[0] * fps), int(np.ceil(span[1] * fps))
    out = v[a:b]
    return out if out.shape[0] >= 5 else v


def visual_reliability(stats: dict | None) -> float:
    if not stats:
        return 0.0
    r = stats.get("mouth_in_frame_rate")
    return float(r if r is not None else stats.get("detect_rate", 0.0))


def load_visual(video_path: str | os.PathLike, cache_dir: str | os.PathLike | None = None
                ) -> tuple[np.ndarray | None, float, dict]:
    """(T x 768 frames or None, r_v, stats) via the AVSR worker. Raises AvsrUnavailable if it is down."""
    from ankahi.visual import avsr_client

    r = avsr_client.features(video_path, out_dir=cache_dir)
    stats = r.get("stats") or {}
    if not r.get("ok"):
        return None, 0.0, stats
    return np.load(r["feats_path"]).astype(np.float32), visual_reliability(stats), stats


def build(audio: np.ndarray | None, sr: int = SR, *, v_frames: np.ndarray | None = None, r_v: float = 0.0,
          layer: int = LAYER, asr_logprob: float | None = None, no_speech_prob: float | None = None,
          audio_layers: dict[int, np.ndarray] | None = None) -> Feats:
    """Assemble matching features. `audio_layers` = precomputed WavLM layers on the trimmed clip."""
    f = Feats(r_v=float(r_v))
    span = None
    if audio is not None and audio.size:
        if sr != SR:
            import librosa

            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR)
        q = audio_quality(audio, SR, asr_logprob, no_speech_prob)
        f.q_a, f.info["quality"] = q["q_a"], q
        seg, span = trim(audio)
        f.info["span"] = span
        x = (audio_layers or wavlm_layers(seg, [layer]))[layer]
        if FRAME_MASK:
            x = x[speech_frames(seg, x.shape[0])]
        f.a_mean = x.mean(axis=0).astype(np.float32)
        f.a_frames = cmn(x)
    if v_frames is not None and len(v_frames):
        v = trim_visual(np.asarray(v_frames, dtype=np.float32), span)
        f.v_mean = v.mean(axis=0).astype(np.float32)
        f.v_frames = cmn(v)
    return f


def save(f: Feats, path: Path) -> None:
    arrs = {k: getattr(f, k) for k in ("a_frames", "a_mean", "v_frames", "v_mean") if getattr(f, k) is not None}
    np.savez(path, q_a=f.q_a, r_v=f.r_v, **arrs)


def load(path: Path, info: dict | None = None) -> Feats:
    z = np.load(path)
    g = lambda k: z[k] if k in z.files else None  # noqa: E731
    return Feats(g("a_frames"), g("a_mean"), g("v_frames"), g("v_mean"), float(z["q_a"]), float(z["r_v"]), info or {})
