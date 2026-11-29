"""Auto-AVSR (Ma et al., ICASSP 2023) VSR core. Runs INSIDE WSL (python 3.10 venv ~/avsr/venv).

Standalone: no ankahi imports (the Windows package is not on the WSL path).
Pipeline: PyAV decode -> resample to 25 fps (LRS3 training rate) -> MediaPipe face detection (4 keypoints)
-> auto_avsr VideoProcess (affine to mean face, 96x96 mouth crop) -> VideoTransform (centre crop 88, gray,
normalise 0.421/0.165) -> conformer encoder (frame features, T x 768) + hybrid CTC/attention beam search.
Code: Apache-2.0. Weights: see docs/research/auto-avsr.md (research use only).
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

AVSR_HOME = Path(os.environ.get("AVSR_HOME", Path.home() / "avsr"))
REPO = AVSR_HOME / "auto_avsr"
CKPT = Path(os.environ.get("AVSR_CKPT", AVSR_HOME / "models" / "vsr_trlrs2lrs3vox2avsp_base.pth"))
TARGET_FPS = 25.0


def _norm_words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """Return (word edit distance, reference length)."""
    r, h = _norm_words(ref), _norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


def read_frames(path: str, target_fps: float = TARGET_FPS):
    """Decode with PyAV, pick the nearest frame to each 1/target_fps tick. Returns (frames RGB T,H,W,3, src_fps)."""
    import av

    frames, times = [], []
    with av.open(path) as c:
        st = c.streams.video[0]
        for f in c.decode(st):
            frames.append(f.to_ndarray(format="rgb24"))
            times.append(float(f.time) if f.time is not None else len(times) / 30.0)
    if not frames:
        raise ValueError("no video frames decoded")
    times = np.asarray(times)
    if len(times) > 1 and times[-1] > times[0]:
        src_fps = (len(times) - 1) / (times[-1] - times[0])
        ticks = np.arange(times[0], times[-1] + 1e-6, 1.0 / target_fps)
        idx = np.clip(np.searchsorted(times, ticks), 0, len(times) - 1)
        left = np.clip(idx - 1, 0, None)
        idx = np.where(np.abs(times[left] - ticks) < np.abs(times[idx] - ticks), left, idx)
    else:
        src_fps, idx = 30.0, np.arange(len(frames))
    return np.stack([frames[i] for i in idx]), float(src_fps)


class AVSR:
    def __init__(self, device: str | None = None, beam_size: int = 10):
        import torch

        sys.path.insert(0, str(REPO))
        from datamodule.transforms import TextTransform, VideoTransform
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
        from lightning import get_beam_search_decoder
        from preparation.detectors.mediapipe.detector import LandmarksDetector
        from preparation.detectors.mediapipe.video_process import VideoProcess

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.text = TextTransform()
        self.model = E2E(len(self.text.token_list), "video", ctc_weight=0.1)
        self.model.load_state_dict(torch.load(CKPT, map_location="cpu"))
        self.model.eval().to(self.device)
        # Beam search is many tiny sequential kernels: on a shared/busy GPU it is far slower than on the CPU, so the
        # decoder runs on a CPU copy (encoder features still come from the GPU model).
        import copy

        self.model_cpu = copy.deepcopy(self.model).cpu().eval() if self.device != "cpu" else self.model
        torch.set_num_threads(int(os.environ.get("AVSR_CPU_THREADS", "8")))
        self.beam = get_beam_search_decoder(self.model_cpu, self.text.token_list, beam_size=beam_size)
        self.beam.to("cpu").eval()
        self.det = LandmarksDetector()
        self.vp = VideoProcess(convert_gray=False)
        self.vt = VideoTransform(subset="test")

    # -- stage 1: ROI -----------------------------------------------------
    def roi(self, path: str):
        t0 = time.time()
        video, src_fps = read_frames(path)
        n = len(video)
        # per-frame detection (full range first, short range fallback) so we can report a detection rate
        lms = self.det.detect(video, self.det.full_range_detector)
        if all(x is None for x in lms):
            lms = self.det.detect(video, self.det.short_range_detector)
        found = sum(x is not None for x in lms)
        stats = {"frames": n, "frames_with_face": int(found), "detect_rate": found / max(n, 1),
                 "src_fps": round(src_fps, 2), "fps_used": TARGET_FPS, "size": list(video.shape[1:3])}
        # keypoint 3 = mouth centre; a mouth centre below ~96% of the frame height means the mouth is cut off
        H = video.shape[1]
        mouth_y = [float(x[3][1]) / H for x in lms if x is not None]
        stats["mouth_y_median"] = round(float(np.median(mouth_y)), 3) if mouth_y else None
        stats["mouth_in_frame_rate"] = round(sum(y < 0.96 for y in mouth_y) / max(n, 1), 3)
        if found == 0:
            stats["error"] = "no face detected in any frame"
            return None, stats
        crops = self.vp(video, lms)  # T,96,96,3 RGB (convert_gray=False, as in the official pipeline)
        stats["roi_s"] = round(time.time() - t0, 2)
        return crops, stats

    # -- stage 2: encoder features + n-best ---------------------------------
    def run(self, path: str, nbest: int = 0, want_feats: bool = True):
        torch = self.torch
        crops, stats = self.roi(path)
        if crops is None:
            return {"stats": stats, "feats": None, "nbest": []}
        with self.lock, torch.no_grad():
            t0 = time.time()
            x = torch.tensor(crops).permute(0, 3, 1, 2)  # T,3,96,96
            x = self.vt(x).to(self.device)  # T,1,88,88
            f = self.model.frontend(x.unsqueeze(0))
            f = self.model.proj_encoder(f)
            enc, _ = self.model.encoder(f, None)
            enc = enc.squeeze(0)
            out = {"stats": stats, "feats": enc.float().cpu().numpy() if want_feats else None, "nbest": []}
            if nbest:
                hyps = self.beam(enc.cpu())[:nbest]
                for h in hyps:
                    ids = torch.tensor([int(i) for i in h.yseq[1:]])
                    txt = self.text.post_process(ids).replace("<eos>", "").strip()
                    out["nbest"].append({"text": txt, "score": float(h.score)})
            stats["model_s"] = round(time.time() - t0, 2)
            stats["enc_shape"] = list(enc.shape)
        return out

    def roi_gray96(self, path: str):
        crops, stats = self.roi(path)
        if crops is None:
            return None, stats
        g = (crops.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8)
        return g, stats
